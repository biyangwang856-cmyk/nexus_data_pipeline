"""Extract native camera frames at the task's measured physical bottleneck."""
import argparse,json
from pathlib import Path
import av
import numpy as np
from PIL import Image,ImageDraw


def hardpoint(run, frames=None):
    source=json.loads((run/'source/request.json').read_text())
    if source['task_id']=='place_in_container':
        events=[json.loads(line) for line in (run/'evidence/skill-execution.jsonl').read_text().splitlines()]
        gates=[event for event in events if event.get('event')=='container_release_gate' and event.get('passed')]
        if not gates:raise ValueError('No verified container release')
        gate=gates[-1]
        return 'container-release',gate['sim_time_s'],{
            key:gate[key] for key in ('object','fit_margin_m','rim_clearance_m','expected_drop_m')}
    if source['task_id']=='insert_building_block':
        report=json.loads((run/'evidence/hole-crossing-audit.json').read_text())
        accepted=[attempt for attempt in report.get('passage_attempts',[]) if attempt['passed']]
        crossing=accepted[-1]['start_time_s'] if accepted else report['first_crossing_times_s'][0]
        return 'crossing',crossing,{'first_crossing_sim_time_s':report['first_crossing_times_s'][0],
            'passage_attempts':report.get('passage_attempts',[])}
    if source['task_id']=='phone_packaging':
        spec=json.loads((run/'evidence/task-spec.json').read_text())
        lid=spec['bindings']['lid']
        events=[json.loads(line) for line in (run/'evidence/skill-execution.jsonl').read_text().splitlines()]
        releases=[event for event in events if event['event']=='packing_release_gate' and event['passed'] and event['object']==lid]
        if not releases:raise ValueError('No physically validated lid release pose was reached')
        event=releases[-1]
        return 'lid-release',event['sim_time_s'],{'object':lid,
            'projected_fit_margin_m':event['projected_fit_margin_m'],'rim_clearance_m':event['rim_clearance_m']}
    if source['task_id']=='put_the_cap_on_the_pen_new':
        events=[json.loads(line) for line in (run/'evidence/stage-evidence.jsonl').read_text().splitlines()]
        seating=next((event for event in events if event['phase']=='cap_connection_gate' and event.get('passed')),None)
        if seating is None:raise ValueError('No measured cap seating event')
        return 'cap-seat',seating['snapshot']['sim_time'],{'official_snap_model':True,
            'measured_insertion_depth_m':seating['measured_insertion_depth_m']}
    if source['task_id']=='weigh_medicine_vial':
        from audit_task_geometry import pose

        verdict=json.loads((run/'evidence/balance-verdict.json').read_text())
        if not verdict['passed']:
            raise ValueError('No verified weighing result')
        if frames is None:
            acceptance=json.loads((run/'acceptance.json').read_text())
            frames=json.loads((Path(acceptance['raw_directory'])/'state.json').read_text())['frames']
        vial=np.asarray([pose(frame,'medicine_vial') for frame in frames])
        pan=np.asarray(verdict['pan_position_m'])
        radial_error=np.linalg.norm(vial[:,:2,3]-pan[:2],axis=1)
        vertical_error=np.abs(vial[:,2,3]-pan[2]-.0295)
        on_pan=(radial_error<=.039) & (vertical_error<.002) & (vial[:,2,2]>np.cos(np.deg2rad(3)))
        first=next((int(index) for index in np.flatnonzero(on_pan)
                    if index+6<=len(frames) and on_pan[index:index+6].all()),None)
        if first is None:
            raise ValueError('No continuous recorded placement on the pan')
        return 'vial-release',frames[first]['time_stamp'],{
            'first_stable_pan_frame':first, 'mean_mass_g':float(np.mean(verdict['mass_g'])),
            'final_door_m':verdict['final_door_m']}
    raise ValueError('No hardpoint review is defined for the task')

def review(run,subdir=None):
    run=Path(run);aligned=run/'evidence/aligned-archive.json'
    raw=Path(json.loads(aligned.read_text())['aligned_recording']) if aligned.exists() else run/'raw'
    frames=json.loads((raw/'state.json').read_text())['frames']
    times=np.asarray([f['time_stamp'] for f in frames]);kind,event_time,evidence=hardpoint(run,frames)
    if not times[0]<=event_time<=times[-1]:raise ValueError('Physical event outside the recorded camera clock')
    offsets=(-.18,.05,.55,1.25,2.50) if kind=='vial-release' else (-.35,-.10,.05,.20,.40)
    requested=[*(event_time+delta for delta in offsets),float(times[-1])]
    indexes=[int(np.argmin(abs(times-t))) for t in requested]
    info=json.loads((raw/'recording_info.json').read_text());output=run/'review'
    if subdir:
        if Path(subdir).name!=subdir or subdir in ('.','..'):raise ValueError('Review subdirectory must be one directory name')
        output=output/subdir
    output.mkdir(parents=True,exist_ok=True)
    if (output/'review-frames.json').exists():raise FileExistsError('Existing review evidence: '+str(output))
    receipt={'hardpoint':kind,'reviewed_event_sim_time_s':event_time,**evidence,'frames':[]}
    if kind=='crossing':receipt['reviewed_crossing_sim_time_s']=event_time
    for name,camera in info['camera_info'].items():
        video=raw/'observations/videos'/camera['output']['video'];sheet=Image.new('RGB',(960,660),'#202020');draw=ImageDraw.Draw(sheet)
        selected=set(indexes);images={}
        with av.open(str(video)) as container:
            for index,frame in enumerate(container.decode(video=0)):
                if index in selected:images[index]=frame.to_image().convert('RGB')
                if len(images)==len(selected):break
        if images.keys()!=selected:raise ValueError('Missing camera frames for hardpoint review: '+name)
        for i,index in enumerate(indexes):
            frame=images[index].copy();frame.thumbnail((476,190))
            x=(i%2)*480;y=(i//2)*220;sheet.paste(frame,(x+(480-frame.width)//2,y+24))
            draw.text((x+8,y+5),f'{name} frame {index}; sim {times[index]:.4f}s',fill='white')
            receipt['frames'].append({'camera':name,'index':index,'sim_time_s':float(times[index])})
        sheet.save(output/(name+'-'+kind+'.jpg'),quality=95)
    (output/'review-frames.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps({'review':str(output),'hardpoint':kind,'sim_time_s':event_time}))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run');parser.add_argument('--subdir')
    args=parser.parse_args();review(args.run,args.subdir)
