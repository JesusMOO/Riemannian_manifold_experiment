"""Run with: python -m pytest experiment_hpo/test_hpo.py -q"""
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

from experiment_hpo import hpo, report


@pytest.fixture(autouse=True)
def isolated_search_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(hpo, 'RESULTS_ROOT', tmp_path / 'hpo_results')
    monkeypatch.setattr(hpo, 'LAST_SEARCH', tmp_path / 'hpo_results/.last_search.json')


def write_run(path, method='radam_ilc', shape='heart', initial_error=2., final_error=.5):
    path.mkdir(parents=True, exist_ok=True)
    count = 1 if method == 'pid' else 10
    target = np.zeros((200, 3))
    q1 = np.zeros((200, 5))
    raw_initial = target.copy()
    raw_initial[:, 0] = initial_error
    final = target.copy()
    final[:, 0] = final_error
    outputs = np.concatenate([raw_initial] * (count - 1) + [final])
    np.savez(path / 'initial_joint_trajectory.npz', initial_joint_position_rad=q1,
             initial_fk_output_xyz_m=raw_initial + 1e-10, initialization_ik_success=np.ones(200, bool))
    values = dict(trial_index=np.repeat(np.arange(1, count+1), 200),
                  knot_index=np.tile(np.arange(1, 201), count),
                  desired_surface_xyz_m=np.tile(target, (count, 1)),
                  mujoco_fk_output_xyz_m=outputs)
    if method == 'pid':
        values.update(nominal_joint_position_rad=q1, measured_nominal_mujoco_fk_xyz_m=raw_initial)
    else:
        values['input_joint_position_rad'] = np.tile(q1, (count, 1))
    np.savez(path / 'sample_arrays.npz', **values)
    manifest = dict(run_status='completed', method=method, initialization_case=shape)
    (path / 'run_manifest.yaml').write_text(yaml.safe_dump(manifest))
    rows = [dict(trial_index=i, trial_status='completed', method=method,
                 initialization_case=shape, tracking_rmse_m=final_error if i==count else initial_error)
            for i in range(1, count+1)]
    report.write_csv(path / 'trial_metrics.csv', rows)


@pytest.mark.parametrize('method', list(hpo.METHODS))
def test_score_uses_raw_ik_output_not_analytical_or_pid_corrected(tmp_path, method):
    write_run(tmp_path, method)
    metrics = report.evaluate_task(tmp_path, method, 'heart')
    assert metrics['initial_rmse_m'] == 2.
    assert metrics['final_rmse_m'] == .5
    assert metrics['ratio'] == .25


@pytest.mark.parametrize('problem', ['missing_trial', 'nan', 'wrong_q1', 'zero_initial'])
def test_invalid_results_rejected(tmp_path, problem):
    write_run(tmp_path, initial_error=0 if problem=='zero_initial' else 2)
    if problem == 'missing_trial':
        p = tmp_path / 'trial_metrics.csv'
        p.write_text('\n'.join(p.read_text().splitlines()[:-1]) + '\n')
    if problem in ('nan', 'wrong_q1'):
        p = tmp_path / 'sample_arrays.npz'
        with np.load(p) as sample:
            values = dict(sample)
        if problem == 'nan':
            values['mujoco_fk_output_xyz_m'][-1, 0] = np.nan
        else:
            values['input_joint_position_rad'][0, 0] = 1
        np.savez(p, **values)
    with pytest.raises(ValueError):
        report.evaluate_task(tmp_path, 'radam_ilc', 'heart')


def tiny_manifest(root, method='radam_ilc'):
    config = root / 'config.yaml'
    config.write_text('test: 1\n')
    combo = dict(combo_id='combo_000', method=method, parameters={'eta_0': .03}, config='config.yaml')
    tasks = [dict(task_id=f"combo_000_{shape}", combo_id='combo_000', method=method,
                  shape=shape, config='config.yaml') for shape in report.SHAPES]
    return dict(combinations=[combo], tasks=tasks, methods=[method])


def completed_state(root, task, initial, final):
    output = root / 'runs' / task['task_id'] / 'attempt_001' / 'output'
    write_run(output, task['method'], task['shape'], initial, final)
    state = dict(status='completed', output_directory=str(output.relative_to(root)),
                 metrics=report.evaluate_task(output, task['method'], task['shape']))
    report.write_json(root / 'runs' / task['task_id'] / 'state.json', state)
    return state


def test_mean_of_ratios_and_only_final_winner(tmp_path):
    manifest = tiny_manifest(tmp_path)
    a, b, c = manifest['tasks']
    completed_state(tmp_path, a, 1, .1)
    completed_state(tmp_path, b, 2, .8)
    result = report.summarize_search(tmp_path, manifest)
    assert result['status'] == 'provisional'
    assert not (tmp_path / 'reports/best_radam_ilc.yaml').exists()
    completed_state(tmp_path, c, 4, 3.2)
    result = report.summarize_search(tmp_path, manifest)
    assert result['status'] == 'final'
    assert result['best']['radam_ilc']['score'] == pytest.approx((.1 + .4 + .8) / 3)
    assert (tmp_path / 'reports/best_radam_ilc.yaml').read_text() == 'test: 1\n'


def test_failure_not_averaged_away(tmp_path):
    manifest = tiny_manifest(tmp_path)
    for task in manifest['tasks'][:2]:
        completed_state(tmp_path, task, 1, .1)
    report.write_json(tmp_path / 'runs' / manifest['tasks'][2]['task_id'] / 'state.json', {'status': 'failed'})
    result = report.summarize_search(tmp_path, manifest)
    assert result['best']['radam_ilc']['status'] == 'no_valid_configuration'
    assert not (tmp_path / 'reports/best_radam_ilc.yaml').exists()


def test_mismatched_initialization_prevents_ranking(tmp_path):
    manifest = tiny_manifest(tmp_path)
    task = manifest['tasks'][0]
    completed_state(tmp_path, task, 1, .1)
    another = dict(task, task_id='different_heart')
    manifest['tasks'].append(another)
    completed_state(tmp_path, another, 2, .1)
    with pytest.raises(ValueError, match='initial RMSE differs'):
        report.summarize_search(tmp_path, manifest)


def test_prepare_full_grid_mapping_batches_and_integrity(tmp_path):
    root = tmp_path / 'search'
    manifest = hpo.prepare_search(root, hpo.CONFIG_DIRECTORY / 'hpo_grid.yaml')
    assert len(manifest['combinations']) == 216
    assert len({t['task_id'] for t in manifest['tasks']}) == 648
    combined = []
    for batch in range(9):
        tasks = hpo.select_tasks(manifest, 24, batch)
        assert len(tasks) == 72
        combined.extend(t['task_id'] for t in tasks)
    assert len(set(combined)) == len(combined) == 648
    cfg = yaml.safe_load((root / manifest['combinations'][0]['config']).read_text())
    opt = cfg['radam_experiment']['optimizer']
    assert opt['eta_0'] == .016
    assert opt['theta_0'] == .98
    assert opt['eta_decay_power'] == opt['theta_approach_power'] == .6
    assert cfg['radam_experiment']['generate_result_plots'] is False
    hpo.load_search(root)
    p = root / manifest['combinations'][0]['config']
    p.write_text(p.read_text() + '\n# changed\n')
    with pytest.raises(ValueError, match='configuration changed'):
        hpo.load_search(root)


def test_theory_grid_validation():
    grid = yaml.safe_load((hpo.CONFIG_DIRECTORY / 'hpo_grid.yaml').read_text())
    with pytest.raises(ValueError, match='p\\*nu'):
        hpo.grid_parameters(grid, .5)
    grid['pid']['kp'].append(grid['pid']['kp'][0])
    with pytest.raises(ValueError, match='duplicate'):
        hpo.grid_parameters(grid, 1)


def fake_evaluate(path, method, shape):
    path.mkdir(parents=True, exist_ok=True)
    for name in report.ARTIFACTS:
        (path / name).write_text('fixture')
    return dict(initial_rmse_m=1., final_rmse_m=.5, ratio=.5, initial_target_sha256=shape,
                artifacts={name: report.file_hash(path / name) for name in report.ARTIFACTS})


def test_scheduler_failure_resume_and_independent_attempts(tmp_path, monkeypatch):
    manifest = tiny_manifest(tmp_path)
    launches = []
    def command(task, root, attempt):
        launches.append(task['task_id'])
        return [sys.executable, '-c', 'import sys; sys.exit(' + ('2' if task['shape']=='circle' else '0') + ')']
    monkeypatch.setattr(hpo, 'task_command', command)
    monkeypatch.setattr(hpo, 'evaluate_task', fake_evaluate)
    first = manifest['tasks'][0]
    prior = tmp_path / 'runs' / first['task_id'] / 'attempt_001'
    prior.mkdir(parents=True)
    (prior / 'console.log').write_text('interrupted log')
    report.write_json(prior.parent / 'state.json', {'status': 'interrupted'})
    result = hpo.run_search(tmp_path, manifest, workers=2, resume=True)
    assert result['completed'] == 2 and result['failed'] == 1
    assert len(launches) == 3
    assert (prior / 'console.log').read_text() == 'interrupted log'
    assert (prior.parent / 'attempt_002').is_dir()
    hpo.run_search(tmp_path, manifest, resume=True)
    assert len(launches) == 3
    with pytest.raises(ValueError, match='--resume'):
        hpo.run_search(tmp_path, manifest)


def test_scheduler_timeout(tmp_path, monkeypatch):
    manifest = tiny_manifest(tmp_path)
    monkeypatch.setattr(hpo, 'task_command', lambda *a: [sys.executable, '-c', 'import time; time.sleep(10)'])
    result = hpo.run_search(tmp_path, manifest, workers=3, timeout_s=.1)
    assert result['failed'] == 3
    for task in manifest['tasks']:
        state = json.loads((tmp_path / 'runs' / task['task_id'] / 'state.json').read_text())
        assert 'timeout' in state['failure_reason']


def test_result_tampering_rejected(tmp_path):
    manifest = tiny_manifest(tmp_path)
    state = completed_state(tmp_path, manifest['tasks'][0], 2, .5)
    (tmp_path / state['output_directory'] / 'trial_metrics.csv').write_text('changed')
    with pytest.raises(ValueError, match='result changed'):
        report.verify_completed(tmp_path, state)


def test_no_shared_config_mutation_and_headless_command():
    config = {'radam_experiment': {'optimizer': {'theta_0': .96}}}
    before = deepcopy(config)
    updated = hpo.apply_parameters(config, 'radam_ilc', {'eta_0': .032, 'beta': .8, 'c_theta': .08, 'p': .9})
    assert config == before
    assert updated['radam_experiment']['optimizer']['theta_0'] == .92
    cmd = hpo.task_command(dict(task_id='task', config='config.yaml', method='pid', shape='heart'), Path('/tmp'), Path('/tmp/attempt'))
    assert cmd[cmd.index('--render-every')+1] == '0'
    assert '--trials' not in cmd
    assert hpo.child_environment()['OPENBLAS_NUM_THREADS'] == '1'


@pytest.mark.parametrize('label,method', [('R-ILC', 'radam_ilc'), ('Adam-ILC', 'euclidean_adam_ilc'),
                                         ('PD-ILC', 'pd_ilc'), ('PID', 'pid')])
def test_simple_algorithm_command_prepares_only_selected_method_and_resumes(tmp_path, monkeypatch, label, method):
    root = tmp_path / 'single'
    monkeypatch.setattr(hpo, 'LAST_SEARCH', tmp_path / 'last_search.json')
    calls = []
    def run(root, manifest, **kwargs):
        calls.append((manifest, kwargs))
        return {'failed': 0}
    monkeypatch.setattr(hpo, 'run_search', run)
    args = [label, '--search-root', str(root)]
    assert hpo.main(args) == 0
    assert hpo.main(['--resume']) == 0
    assert len(calls) == 2
    for manifest, kwargs in calls:
        assert manifest['methods'] == [method]
        assert len(manifest['combinations']) == 54
        assert len(manifest['tasks']) == 162
        assert {task['method'] for task in manifest['tasks']} == {method}
        assert kwargs['resume'] is True
        assert kwargs['workers'] == 4
    assert hpo.main(['PID' if method != 'pid' else 'R-ILC', '--search-root', str(root)]) == 1


def test_resume_without_history_does_not_prepare_or_run(tmp_path, monkeypatch):
    monkeypatch.setattr(hpo, 'LAST_SEARCH', tmp_path / 'no_history.json')
    monkeypatch.setattr(hpo, 'prepare_search', lambda *a, **kw: pytest.fail('must not prepare'))
    monkeypatch.setattr(hpo, 'run_search', lambda *a, **kw: pytest.fail('must not run'))
    assert hpo.main(['--resume']) == 1


def test_resume_restores_last_search_and_batch_with_default_four_workers(tmp_path, monkeypatch):
    root = tmp_path / 'previous_search'
    root.mkdir()
    manifest = tiny_manifest(root, method='pid')
    pointer = tmp_path / 'last_search.json'
    report.write_json(pointer, dict(search_root=str(root), batch_size=1, batch_index=0, timeout_seconds=60))
    monkeypatch.setattr(hpo, 'LAST_SEARCH', pointer)
    monkeypatch.setattr(hpo, 'load_search', lambda *a, **kw: manifest)
    calls = []
    def run(search_root, loaded, **kwargs):
        calls.append((search_root, kwargs))
        return {'failed': 0}
    monkeypatch.setattr(hpo, 'run_search', run)
    assert hpo.main(['--resume']) == 0
    assert calls == [(root, dict(workers=4, batch_size=1, batch_index=0, resume=True, timeout_s=60))]
    assert hpo.main(['--resume', '--workers', '2']) == 0
    assert calls[-1][1]['workers'] == 2



def make_four_searches(monkeypatch, *, omit=None, incomplete=None, failed=None):
    manifests = {}
    for method in hpo.METHODS:
        if method == omit:
            continue
        root = hpo.RESULTS_ROOT / method
        root.mkdir(parents=True)
        manifest = tiny_manifest(root, method)
        (root / 'search_manifest.yaml').write_text(yaml.safe_dump(manifest))
        manifests[root] = manifest
        for task in manifest['tasks']:
            if method == incomplete and task['shape'] == 'triangle':
                continue
            if method == failed:
                report.write_json(root / 'runs' / task['task_id'] / 'state.json', {'status': 'failed'})
            else:
                completed_state(root, task, 2, .5)
        report.summarize_search(root, manifest)
        assert not (root / 'reports/best_parameters.yaml').exists()
    def load(root, check_runtime):
        assert check_runtime is False
        return manifests[root]
    monkeypatch.setattr(hpo, 'load_search', load)
    monkeypatch.setattr(hpo, 'run_search', lambda *a, **kw: pytest.fail('summary must not run experiments'))
    return manifests


def test_four_algorithms_export_one_total_only_on_summary(monkeypatch):
    make_four_searches(monkeypatch)
    target = hpo.RESULTS_ROOT / 'best_parameters.yaml'
    assert not target.exists()
    assert hpo.main(['--summary']) == 0
    best = yaml.safe_load(target.read_text())
    assert set(best) == set(hpo.METHODS)
    assert all(winner['score'] == .25 for winner in best.values())
    assert list(hpo.RESULTS_ROOT.rglob('best_parameters.yaml')) == [target]
    assert hpo.main(['--summary']) == 0


@pytest.mark.parametrize('condition,reason', [('omit','missing_search'), ('incomplete','incomplete_search'),
                                             ('failed','no_valid_configuration')])
def test_all_four_required_and_stale_total_removed(monkeypatch, condition, reason):
    make_four_searches(monkeypatch, **{condition: 'pid'})
    target = hpo.RESULTS_ROOT / 'best_parameters.yaml'
    target.write_text('old result')
    result = hpo.summarize_all()
    assert result['status'] == 'waiting'
    assert result['waiting'] == {'pid': reason}
    assert not target.exists()


def test_registered_custom_search_directories(monkeypatch, tmp_path):
    manifests = make_four_searches(monkeypatch)
    old = hpo.RESULTS_ROOT / 'pid'
    custom = tmp_path / 'custom_pid'
    old.rename(custom)
    manifests[custom] = manifests.pop(old)
    hpo.register_search(custom, ['pid'])
    result = hpo.summarize_all()
    assert result['status'] == 'final'
    assert result['best']['pid']['search_root'] == str(custom)


def test_combined_search_supports_all_four(monkeypatch):
    manifests = make_four_searches(monkeypatch)
    root = hpo.RESULTS_ROOT / 'combined'
    root.mkdir()
    combined = {'methods': list(hpo.METHODS), 'tasks': [], 'combinations': []}
    for method, old in [(method, hpo.RESULTS_ROOT / method) for method in hpo.METHODS]:
        part = manifests[old]
        combo = dict(part['combinations'][0], combo_id=method + '_000', config=method + '.yaml')
        (root / combo['config']).write_text('test: 1\n')
        combined['combinations'].append(combo)
        for task in part['tasks']:
            task = dict(task, task_id=method + '_' + task['shape'], combo_id=combo['combo_id'])
            task['task_id'] = combo['combo_id'] + '_' + task['shape']
            combined['tasks'].append(task)
            completed_state(root, task, 2, .5)
    (root / 'search_manifest.yaml').write_text(yaml.safe_dump(combined))
    manifests[root] = combined
    hpo.register_search(root, list(hpo.METHODS))
    assert hpo.summarize_all()['status'] == 'final'


def test_different_initial_error_prevents_combining(monkeypatch):
    manifests = make_four_searches(monkeypatch)
    root = hpo.RESULTS_ROOT / 'pid'
    completed_state(root, manifests[root]['tasks'][0], 3, .5)
    with pytest.raises(ValueError, match='initial trajectory'):
        hpo.summarize_all()
    assert not (hpo.RESULTS_ROOT / 'best_parameters.yaml').exists()


def test_summary_without_searches_waits_and_excludes_resume():
    result = hpo.summarize_all()
    assert set(result['waiting']) == set(hpo.METHODS)
    assert not (hpo.RESULTS_ROOT / 'best_parameters.yaml').exists()
    with pytest.raises(SystemExit):
        hpo.parse_args(['--resume', '--summary'])
