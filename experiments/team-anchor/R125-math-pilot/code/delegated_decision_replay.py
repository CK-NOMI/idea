"""CPU replay of the calibrated decision and next cloud tensor under the same delegated placement."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch

from score_pilot import read_grid


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def tensor_digest(tensor):
    return sha(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())


def exact(x, y, label):
    require(x.shape == y.shape and x.dtype == y.dtype and tensor_digest(x) == tensor_digest(y),
            'delegated tensor differs: '+label)
    return tensor_digest(x)


def regional(clients):
    return [((clients[i].float()+clients[i+1].float())*.5).to(clients[0].dtype) for i in (0, 2)]


def cloud(edges, alpha):
    return (edges[0].float()*alpha + edges[1].float()*(1-alpha)).to(edges[0].dtype)


def reconstruct(snapshot):
    w = snapshot['weights']
    for step in (0, 1):
        clients = [w[f'round{step}_client{i}'] for i in range(4)]
        edges = regional(clients)
        for i, edge in enumerate(edges):
            exact(edge, w[f'round{step}_edge{i}'], f'round{step}_edge{i}')
    menu = {v: cloud(edges, alpha) for v, alpha in [('cloud', .5), ('minus', .4), ('plus', .6)]}
    for v, value in menu.items():
        exact(value, w[v], v)
    return menu


def summarize(grid, docs, versions, arms, repeats):
    # All four trajectories count, and all repeats for a given question carry equal weight.
    table = {}
    for v in versions:
        for arm in arms:
            groups = {doc:[grid[v, arm, doc, r] for r in range(repeats)] for doc in docs}
            seconds = sum(mean(row[0] for row in responses) for responses in groups.values())
            accuracy_by_question = {doc:mean(row[1] for row in group) for doc,group in groups.items()}
            quality = {e: mean(accuracy_by_question[doc] for doc in docs if docs[doc]['region'] == e)
                       for e in sorted({d['region'] for d in docs.values()})}
            quality['all'] = mean(accuracy_by_question.values())
            blocks = sum(row[3] for group in groups.values() for row in group)
            accepted = sum(row[4] for group in groups.values() for row in group)
            table[v,arm] = dict(seconds=seconds, quality=quality, blocks=blocks, accepted=accepted)
    return table


def choose(table, versions, arms, cloud_ar_quality_gate):
    def feasible(x, ref):
        return all(table[x]['quality'][e] >= q for e,q in table[ref]['quality'].items())

    def duration(pair):
        return table[pair]['seconds']

    ranked_arms = [arm for arm in arms if not cloud_ar_quality_gate or feasible(('cloud', arm), ('cloud', 'ar'))]
    common = min([('cloud', a) for a in ranked_arms], key=duration)
    sd = [a for a in ranked_arms if a != 'ar']
    result = {'reference':common, 'technical_ar_control':('cloud','ar'), 'feedback_choice':common,
              'verifier_choice':common, 'verifier_choice_before_reference_guard':None,
              'verifier_feedback_off':None, 'verifier_feedback_off_same_deployed_engine':None,
              'feedback_off':None, 'sd_intervention_observed':False}
    if not sd:
        return result
    base_sd = min([('cloud', a) for a in sd], key=duration)
    feasible_sd = [(v,base_sd[1]) for v in versions if feasible((v,base_sd[1]), base_sd)]
    time_pick = min(feasible_sd, key=duration)
    if duration(time_pick) < duration(common) and feasible(time_pick, common):
        result['feedback_choice'] = time_pick
    result['feedback_off'] = ('cloud', result['feedback_choice'][1])
    result['verifier_feedback_off'] = base_sd
    eligible = [p for p in feasible_sd if duration(p) <= duration(base_sd) and table[p]['blocks'] > 0]
    if eligible:
        best = max(eligible, key=lambda p: Fraction(table[p]['accepted'],table[p]['blocks']))
        result['verifier_choice_before_reference_guard'] = best
        result['sd_intervention_observed'] = True
        if feasible(best,common) and duration(best) <= duration(common):
            result['verifier_choice'] = best
    result['verifier_feedback_off_same_deployed_engine'] = ('cloud', result['verifier_choice'][1])
    return result


def compare_lock(choices, frozen, menu):
    results = {}
    for key, action in choices.items():
        stored = frozen[key]
        if isinstance(action, tuple):
            require(list(action) == stored, f'flat decision differs on {key}')
            results[key] = {'pair':list(action), 'tensor_sha256':tensor_digest(menu[action[0]])}
        else:
            require(action == stored, f'flat fallback differs on {key}')
            results[key] = action
    return results


def observed_activity(root, docs, versions, arms, repeats, data_sha, snapshot_sha):
    # Include counters even for an engine whose greedy canary later failed.
    activity = {arm:{'sample_groups':0, 'groups_with_counters':0, 'blocks':0, 'proposed':0, 'accepted':0} for arm in arms}
    inputs = []
    seen = set()
    for path in sorted(root.rglob('bench_runs.jsonl')):
        m = load(path.with_name('manifest.json'))
        arm = m['arm']
        if m['args']['split'] != 'cal' or arm not in arms or str(m['args'].get('greedy_trace','false')).lower() == 'true':
            continue
        require(m['input_sha256'] == data_sha and m['snapshot_file_sha256'] == snapshot_sha, 'unexpected counter source')
        inputs.append({'source':str(path.relative_to(root)), 'sha256':sha(path.read_bytes())})
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row['mode']!='sample' or row['version'] not in versions or not row.get('timing_eligible',True):
                continue
            key=(arm,row['version'],row['id'],row['repeat'])
            require(row['split']=='cal' and row['arm']==arm and row['id'] in docs and key not in seen and
                    0<=row['repeat']<repeats and row['group_size']==len(row['answers'])==4, 'invalid raw counter cohort')
            seen.add(key)
            item=activity[arm]
            item['sample_groups']+=1
            if row['spec_counters'] is not None:
                item['groups_with_counters']+=1
                for label,field in [('blocks','num_drafts'),('proposed','num_draft_tokens'),('accepted','num_accepted_tokens')]:
                    value=row['spec_counters'][field]
                    require(type(value) is int and value>=0,'invalid counter')
                    item[label]+=value
    for item in activity.values():
        if item['groups_with_counters'] == 0:
            for label in ('blocks','proposed','accepted'):
                item[label] = None
    return {'planned_groups_each_arm':len(docs)*len(versions)*repeats,'groups_and_counts':activity,'sources':inputs,
            'usage':'Includes rejected arms for activity reporting. Only admitted arms enter decision ranking.'}


def after_training(folder, lock_sha, menu, actions):
    outcome, checkpoint = load(folder/'continuation.json'), folder/'snapshots.pt'
    require(outcome['lock_sha256'] == lock_sha and outcome['continued_snapshot_sha256'] == sha(checkpoint.read_bytes()),
            'continued checkpoint or lock changed')
    selected = actions[outcome['choice']]
    require(selected and list(selected) == outcome['deployed_version_decoder'], 'continued deployment differs')
    w = torch.load(checkpoint, map_location='cpu', weights_only=True)['weights']
    start = exact(menu[selected[0]], w['deployed_start'], 'deployed_start')
    clients = [w[f'next_client{i}'] for i in range(4)]
    edges = regional(clients)
    end = cloud(edges, .5)
    exact(end, w['next_cloud'], 'next_cloud')
    transport = load(folder/'loopback.json')
    expected = {f'client{i}_to_edge{i//2}':tensor_digest(c) for i,c in enumerate(clients)}
    payload_size = clients[0].numel()*clients[0].element_size()
    for i,e in enumerate(edges):
        expected[f'edge{i}_to_cloud'] = exact(e, w[f'next_edge{i}'], f'next_edge{i}')
    for side in ('sends','receives'):
        require(len(transport[side]) == 6 and {r['link']:r['payload_sha256'] for r in transport[side]} == expected,
                'recorded TCP payload does not match delegated state on '+side)
        require(all(r['payload_bytes'] == payload_size for r in transport[side]), 'message size mismatch')
    require(transport['final_payload_sha256'] == tensor_digest(end), 'socket output hash mismatch')
    update_norm = float((end.float()-menu[selected[0]].float()).norm())
    require(abs(update_norm-outcome['formal_update_l2']) <= 1e-6*max(1,update_norm), 'continued delta differs')
    return {'choice':outcome['choice'], 'pair':list(selected), 'technical_control_only':outcome['choice']=='technical_ar_control',
            'matches_verifier_pair_on_this_lock':selected == actions['verifier_choice'],
            'deployed_start_sha256':start, 'recomputed_next_cloud_sha256':tensor_digest(end),
            'recomputed_formal_update_l2':update_norm, 'loopback_json_sha256':sha((folder/'loopback.json').read_bytes()),
            'continuation_json_sha256':sha((folder/'continuation.json').read_bytes()),
            'next_client_to_edge_and_edge_to_cloud_payload_sha256':expected, 'recorded_socket_sends_and_receives_match':True,
            'two_delegated_edges_and_cloud_match_saved_tensors':True, 'shared_continuation_file_sha256':sha(checkpoint.read_bytes()),
            'physical_flat_run_seconds':None, 'independently_resampled_flat_policy_group':False}


def run(a):
    lock = load(a.lock)
    require(lock['stage']=='cal', 'calibration-only replay')
    versions, arms, repeats = lock['versions'], lock['requested_arms'], lock['repeats']
    require(versions == ['cloud','minus','plus'] and arms[0]=='ar', 'unsupported fixed action ordering')
    data_sha = sha(a.data.read_bytes())
    require(lock['data_sha256']==data_sha and sha(a.snapshots.read_bytes())==lock['profile']['snapshot_file_sha256'], 'wrong inputs')
    shared_protocol = versions + lock.get('controls',[])
    admitted,screen = ['ar'],{'ar':{'admitted':True}}
    for arm in arms[1:]:
        try:
            read_grid(a.runs,a.data,'cal',shared_protocol,['ar',arm],repeats)
        except (ValueError,FileNotFoundError,KeyError) as err:
            screen[arm]={'admitted':False,'reason':str(err)}
        else:
            admitted.append(arm)
            screen[arm]={'admitted':True}
    require(admitted == lock['arms'], 'raw evidence and locked decoder admission differ')
    docs,grid,evidence,profile=read_grid(a.runs,a.data,'cal',shared_protocol,admitted,repeats)
    require(profile==lock['profile'] and evidence==lock['evidence'] and list(docs)==lock['docs'], 'raw calibration or benchmark source differs')
    table=summarize(grid,docs,versions,admitted,repeats)
    for pair,item in table.items():
        target=lock['groups']['/'.join(pair)]
        require((item['blocks'],item['accepted'])==(target['speculative_blocks_all_repeats'],target['accepted_draft_tokens_all_repeats']),
                'saved count differs from raw accepted or proposed blocks')
    menu=reconstruct(torch.load(a.snapshots,map_location='cpu',weights_only=True))
    actions=choose(table,versions,admitted,False)
    filtered=choose(table,versions,admitted,True)
    lock_sha=sha(a.lock.read_bytes())
    return {'inputs':{'lock_sha256':lock_sha,'source_data_sha256':data_sha,'calibration_evidence':evidence,
                      'snapshots_sha256':sha(a.snapshots.read_bytes())}, 'calibration_screen':screen,
            'candidate_replay_sha256':{v:tensor_digest(x) for v,x in menu.items()},
            'raw_calibration_statistics':{'/'.join(k):v for k,v in table.items()},
            'all_observed_activity':observed_activity(a.runs,docs,versions,arms,repeats,data_sha,profile['snapshot_file_sha256']),
            'actual_primary':compare_lock(actions,lock['selection'],menu),
            'supplemental_cloud_ar_quality_gate':compare_lock(filtered,lock['supplemental_cloud_ar_quality_screen_selection'],menu),
            'continuations':[after_training(folder,lock_sha,menu,actions) for folder in (a.continuation or [])],
            'scope':'The admission validator is shared with the HFL scorer. The controller separately reduces raw group times, rewards and actual counts, selects using its own implementation, and recomputes BF16 tensors from saved client messages. Reuse of the same clients, delegated placement, clock, raw observations and realized updates is explicit. Only the recorded branch is verified. No second physical traffic, group draws, independent latency, or two-system time to quality was measured.'}


def self_test():
    from tempfile import TemporaryDirectory
    from loopback_aggregate import reduce_loopback

    versions = ['cloud','minus','plus']
    table={}
    for i,v in enumerate(versions):
        for arm in ['ar','mtp1']:
            table[v,arm]={'quality':{0:.5,1:.5,'all':.5},'seconds':10 if arm=='ar' else [8,4,6][i],
                          'blocks':0 if arm=='ar' else 10,'accepted':0 if arm=='ar' else [5,7,9][i]}
    actions=choose(table,versions,['ar','mtp1'],False)
    require(actions['feedback_choice']==('minus','mtp1') and actions['verifier_choice']==('plus','mtp1'), 'verifier test failed')
    fallback=choose(table,versions,['ar'],False)
    require(fallback['verifier_choice']==('cloud','ar') and not fallback['sd_intervention_observed'], 'AR-only fallback failed')
    table['cloud','ar']['seconds']=3
    require(choose(table,versions,['ar','mtp1'],False)['verifier_choice']==('cloud','ar'), 'cross-engine time guard failed')
    table['cloud','mtp1']['quality'][0]=0
    require(choose(table,versions,['ar','mtp1'],True)['verifier_feedback_off'] is None, 'quality rejection failed')
    with TemporaryDirectory() as d:
        root=Path(d)
        clients={i:(torch.arange(16)*.25+i*.1).to(torch.bfloat16) for i in range(4)}
        edges,actual,report=reduce_loopback(clients)
        x = clients[0].clone()
        weights=dict(deployed_start=x,next_cloud=actual)
        weights.update({f'next_client{i}':t for i,t in clients.items()})
        weights.update({f'next_edge{i}':t for i,t in enumerate(edges)})
        torch.save({'weights':weights},root/'snapshots.pt')
        (root/'loopback.json').write_text(json.dumps(report))
        outcome={'choice':'technical_ar_control','deployed_version_decoder':['cloud','ar'],'lock_sha256':'fixture',
                 'formal_update_l2':float((x.float()-actual.float()).norm()),
                 'continued_snapshot_sha256':sha((root/'snapshots.pt').read_bytes())}
        (root/'continuation.json').write_text(json.dumps(outcome))
        result=after_training(root,'fixture',{'cloud':x},actions)
        require(result['technical_control_only'] and not result['matches_verifier_pair_on_this_lock'], 'technical branch attribution')
        report['sends'][0]['payload_sha256']='bad'
        (root/'loopback.json').write_text(json.dumps(report))
        try:
            after_training(root,'fixture',{'cloud':x},actions)
        except ValueError:
            pass
        else:
            raise AssertionError('modified socket payload passed')
    return {'passed':True,'scope':'synthetic CPU checks only','checks':['timing vs verifier divergence','no eligible SD',
            'cross-engine time/quality gates','technical-only continuation, two edges and cloud','altered TCP hash rejected']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    for name in ('runs','lock','data','snapshots','out'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--continuation',type=Path,action='append', help='Completed branch directory; repeat for each')
    a=p.parse_args()
    if not a.self_test and not all((a.runs,a.lock,a.data,a.snapshots,a.out)):
        p.error('runs, lock, data, snapshots and out are required')
    output=self_test() if a.self_test else run(a)
    if a.out:
        with a.out.open('x') as stream:
            json.dump(output,stream,indent=2); stream.write('\n')
    else:
        print(json.dumps(output,indent=2))
