#!/usr/bin/env python3
"""Recount one inference run from its native records; no cross-run comparison."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
LIBERO=('libero_spatial','libero_object','libero_goal','libero_10')
META=('easy','medium','hard','very_hard')
LABELS={'libero_spatial':'Spatial','libero_object':'Object','libero_goal':'Goal','libero_10':'Long',
        'easy':'Easy','medium':'Medium','hard':'Hard','very_hard':'Very Hard'}


def success_flag(value):
    if not isinstance(value,(bool,int)) or value not in (0,1):
        raise ValueError('Invalid success flag: '+repr(value))
    return int(value)


class Records:
    def __init__(self,expected):
        self.expected=expected;self.cases={};self.blocks={};self.tasks=set()
    def add(self,group,task,episode,success):
        if group not in self.expected:raise ValueError('Unknown result group: '+str(group))
        key=(group,str(task),int(episode))
        if key in self.cases:raise ValueError('Duplicate episode: '+str(key))
        self.cases[key]=success_flag(success)
    def block(self,group,task,n,s):
        key=(group,str(task))
        if key in self.tasks:raise ValueError('Duplicate task: '+str(key))
        self.tasks.add(key)
        if not isinstance(n,int) or not isinstance(s,int) or not 0<=s<=n:
            raise ValueError('Invalid task counts: '+str(key))
        self.blocks[key]=(n,s)
    def result(self,phase):
        groups={}
        for group,target in self.expected.items():
            values=[v for (g,_,_),v in self.cases.items() if g==group]
            blocks=[v for (g,_),v in self.blocks.items() if g==group]
            n=len(values)+sum(v[0] for v in blocks);s=sum(values)+sum(v[1] for v in blocks)
            if n>target:raise ValueError(f'{group}: {n} episodes exceed target {target}')
            groups[group]=counts(n,s,target)
        n=sum(g['episodes'] for g in groups.values());s=sum(g['successes'] for g in groups.values())
        target=sum(self.expected.values())
        complete=n==target and n>0 and all(g['episodes']==g['expected_episodes'] for g in groups.values())
        status='failed' if phase=='failed' else 'complete' if phase=='complete' and complete else 'incomplete' if phase=='complete' else 'running'
        return {'status':status,'overall':counts(n,s,target),'suites':groups}


def counts(n,s,target):
    return {'episodes':n,'successes':s,'expected_episodes':target,
            'success_rate':s/n if n else None,'success_rate_percent':100*s/n if n else None}


def collect_results(output,profile,smoke=False,phase='running',strict=False):
    output=Path(output);pending=[]
    def read(path):
        if not path.is_file():return None
        try:return json.loads(path.read_text())
        except (json.JSONDecodeError,OSError):
            if strict:raise
            pending.append(str(path.relative_to(output)));return None
    def lines(path):
        if not path.is_file():return []
        rows=[]
        for line in path.read_text().splitlines(keepends=True):
            if not line.strip():continue
            if not line.endswith('\n') and not strict:break
            rows.append(json.loads(line))
        return rows
    def task_files(group,name):
        for path in sorted((output/group).glob('task_*/'+name)):
            match=re.fullmatch(r'task_(\d{1,2})',path.parent.name)
            if not match:continue
            task=int(match.group(1))
            if not 0<=task<(1 if smoke else 10):raise ValueError('Unexpected task ID: '+str(path))
            yield task,path
    def episode_index(row,key,limit):
        value=row[key]
        if not isinstance(value,int) or not 0<=value<limit:raise ValueError('Invalid episode index: '+repr(value))
        return value
    timing=profile.get('kind')=='matched_timing'
    if timing:
        manifest=read(output/'timing_manifest.json') or {}
        methods=manifest.get('methods',['H50','PACE','AutoHorizon','AAC','VTR'])
        suites=manifest.get('suites',[LIBERO[0]] if smoke else list(LIBERO))
        episodes=manifest.get('episodes_per_task',1 if smoke else 50)
        tasks=manifest.get('task_ids',[0] if smoke else list(range(10)))
        expected={g:len(tasks)*episodes if g in suites else 0 for g in LIBERO}
        summary=read(output/'timing_summary.json') or {}
        result={'experiment':profile['id'],'benchmark':'libero','run_status':phase,'methods':{}}
        for method in methods:
            records=Records(expected)
            for path in sorted((output/'episodes'/method).glob('*/task_*/episode_*.json')):
                row=read(path)
                if row is None:continue
                if row['method']!=method or row['task_id'] not in tasks:raise ValueError('Timing identity mismatch: '+str(path))
                i=episode_index(row,'episode',episodes)
                records.add(row['suite'],row['task_id'],i,row['success'])
            item=records.result(phase)
            if phase=='complete' and summary.get('status')=='complete':
                item['timing']=summary['methods'][method]
                if item['timing']['episodes']!=item['overall']['episodes'] or item['timing']['successes']!=item['overall']['successes']:
                    raise ValueError('Timing summary count mismatch: '+method)
            result['methods'][method]=item
        result['status']='failed' if phase=='failed' else 'complete' if phase=='complete' and all(m['status']=='complete' for m in result['methods'].values()) and summary.get('status')=='complete' else 'incomplete' if phase=='complete' else 'running'
        result['completed_episodes']=sum(item['overall']['episodes'] for item in result['methods'].values())
        result['expected_episodes']=sum(item['overall']['expected_episodes'] for item in result['methods'].values())
        if phase=='complete' and result['status']!='complete':
            for item in result['methods'].values():item['status']='incomplete'
    elif profile['benchmark']=='libero':
        expected={g:(1 if smoke else 500) if not smoke or g==LIBERO[0] else 0 for g in LIBERO}
        records=Records(expected);limit=1 if smoke else 50
        if profile['family']=='dp' or profile['id']=='pi0_libero_autohorizon':
            for row in lines(output/'episodes.jsonl'):
                task=row['task_id'];group=row['suite']
                if not 0<=task<(1 if smoke else 10):raise ValueError('Unexpected task ID')
                records.add(group,task,episode_index(row,'trial',limit),row['success'])
        elif profile['family']=='fastwam':
            for group in LIBERO:
                for task,path in task_files(group,'eval_info.json'):
                    data=read(path)
                    if data is None:continue
                    values=[flag for item in data.get('per_task',[]) for flag in item['metrics']['successes']]
                    if values:
                        n=len(values);s=sum(success_flag(v) for v in values)
                        native=data.get('overall',{})
                        if native.get('n_episodes',n)!=n or native.get('n_success',s)!=s:raise ValueError('FastWAM count mismatch')
                    else:n=data['overall']['n_episodes'];s=data['overall']['n_success']
                    if n>limit:raise ValueError('Too many task episodes')
                    records.block(group,task,n,s)
        else:
            for group in LIBERO:
                for task,path in task_files(group,'summary.json'):
                    data=read(path)
                    if data is None:continue
                    if data.get('suite',group)!=group or data.get('task_id',task)!=task:raise ValueError('Task summary identity mismatch')
                    rows=data['episode_results'];n=len(rows);s=sum(success_flag(row['success']) for row in rows)
                    if data.get('episodes',data.get('completed_episodes',n))!=n or data.get('successes',s)!=s:raise ValueError('Task summary count mismatch')
                    for row in rows:records.add(group,task,episode_index(row,'episode',limit),row['success'])
        result={'experiment':profile['id'],'benchmark':'libero','run_status':phase,**records.result(phase)}
    else:
        tasks=json.loads((ROOT/'assets/metaworld_config.json').read_text())['DIFFICULTY_TO_TASKS']
        task_group={task:group for group,names in tasks.items() for task in names}
        expected={g:(1 if g=='easy' else 0) if smoke else len(tasks[g])*40 for g in META}
        records=Records(expected);limit=1 if smoke else 40
        def add_row(row):
            task=row['task'];group=task_group[task]
            if smoke and task!='reach-v3':raise ValueError('Unexpected smoke task')
            if 'difficulty' in row and row['difficulty']!=group:raise ValueError('MetaWorld group mismatch')
            if 'episode' in row:i=episode_index(row,'episode',limit)
            else:
                i=row['seed']-1000
                if not 0<=i<limit:raise ValueError('Unexpected MetaWorld seed')
            records.add(group,task,i,row['success'])
        root_rows=output/'episodes.jsonl'
        if root_rows.is_file():
            for row in lines(root_rows):add_row(row)
        else:
            def add_info(path):
                data=read(path)
                if data is None:return
                for item in data.get('per_task',[]):
                    name=item['task_group'];task_id=item['task_id']
                    if name in tasks:
                        group=name
                        if not isinstance(task_id,int) or not 0<=task_id<len(tasks[group]):raise ValueError('Invalid MetaWorld task ID')
                        task=tasks[group][task_id]
                    else:task=name;group=task_group[task]
                    if smoke and task!='reach-v3':raise ValueError('Unexpected smoke task')
                    for i,success in enumerate(item['metrics']['successes']):
                        if i>=limit:raise ValueError('Too many MetaWorld episodes')
                        records.add(group,task,i,success)
            for group in META:
                path=output/group/'episodes.jsonl'
                if path.is_file():
                    for row in lines(path):add_row(row)
                else:add_info(output/group/'eval_info.json')
            if not records.cases:add_info(output/'eval_info.json')
        result={'experiment':profile['id'],'benchmark':'metaworld','run_status':phase,**records.result(phase)}
    if pending and result['status']=='complete':result['status']='incomplete'
    result['pending_sources']=pending
    result['smoke']=bool(smoke)
    result['updated_at_utc']=datetime.now(timezone.utc).isoformat()
    return result


def format_results(report):
    names=LIBERO if report['benchmark']=='libero' else META
    headers=['Experiment',*[LABELS[n] for n in names],'Overall success','Successes','Progress','Status']
    rows=report.get('methods',{report['experiment']:report})
    output=['\n['+report['experiment']+(' smoke' if report.get('smoke') else '')+']','| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
    def rate(value):return '—' if value is None else f'{value:.2f}%'
    for name,item in rows.items():
        total=item['overall'];status={'complete':'Complete','running':'Running','failed':'Failed','incomplete':'Incomplete'}[item['status']]
        values=[name,*[rate(item['suites'][g]['success_rate_percent']) for g in names],
                rate(total['success_rate_percent']),str(total['successes']),f"{total['episodes']}/{total['expected_episodes']}",status]
        output.append('| '+' | '.join(values)+' |')
        timing=item.get('timing')
        if timing:
            output.append(f"{name}: mean time over all episodes {timing['mean_all_seconds']:.4f} seconds")
    return '\n'.join(output)+'\n'


def save_report(output,report):
    path=Path(output)/'aggregate_summary.json'
    temporary=path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    temporary.replace(path)
