"""Daily decide report contracts with synthetic main-event rows."""
from datetime import UTC, date, datetime
import json

import pytest

from scripts import jev_decide_report as jd

NOW = datetime(2026, 11, 26, 17, tzinfo=UTC)
DAY = date(2026, 11, 26)
ZERO = ('Jev 打回日报\n统计日: 2026-11-26 (Asia/Shanghai)\n'
        '判定: 0 条 | 打回: 0 次 | 重写失败放行: 0 条\n'
        '判违规未打回: 0 条 | Jev 异常放行: 0 条\n打回按规则: 无\n未打回按规则: 无\n')


def row(**changes):
    return dict(dict(ts='2026-11-26T03:49:50.662276+00:00', session_id='private',
        platform='feishu', turn_id='private', violation=None, violated_rules=[], analysis='',
        severity=None, rewritten=False, reply_chars=834, judge_ms=0, rewrite_ms=0,
        error=None, reply_text='private', rewritten_text='private', jev_error=None,
        jev_results={'2. **不重复用户的问题**。直接给答案。': dict(violation=False,
                     confidence=.46, probabilities=dict(ok=.73, violation=.27), choice='ok')},
        jev_conclusion=False, jev_overall_confidence=.46, jev_overall_probability=.73,
        jev_training_status='decided'), **changes)


def report(rows):
    return jd.build_report(enumerate(rows, 1), DAY)


def write_log(tmp_path, rows):
    path = tmp_path / 'events.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    return path


def test_categories_and_fail_open():
    rows = [row(), row(jev_conclusion=True, rewritten=True),
            row(jev_conclusion=True, error='HTTPStatusError: secret'), row(jev_conclusion=True)]
    rows += [row(jev_training_status=s, jev_error='TimeoutError') for s in
             ('decide_timeout', 'decide_error', 'decide_unconfigured', 'decide_future')]
    rows += [row(jev_conclusion=1)]
    result = report(rows)
    assert result['counts'] == dict(judged=4, rejected=2, rewrite_failed=1, below_threshold=1,
        compliant=1, anomalies=dict(decide_timeout=1, decide_error=1,
        decide_unconfigured=1, decide_other=2), anomaly_total=5)
    assert [i['category'] for i in result['items'][:4]] == [
        'compliant', 'rejected', 'rejected', 'below_threshold']
    assert result['items'][2]['error'] == 'HTTPStatusError'
    assert result['items'][4]['error'] == 'TimeoutError'
    assert '打回: 2 次 (50.0%)' in jd.summary_text(result)


def test_shanghai_boundary():
    rows = [row(ts='2026-11-26T15:59:59+00:00'), row(ts='2026-11-26T16:00:00+00:00')]
    assert report(rows)['counts']['judged'] == 1
    assert jd.build_report(enumerate(rows, 1), date(2026, 11, 27))['items'][0]['line_id'] == 2


def test_rule_counts_order_cap_and_confidence():
    results = {f'{n}. rule': dict(violation=True, confidence=n / 100) for n in range(1, 13)}
    results['unnumbered'] = dict(violation=True, confidence=.99)
    results['4. duplicate'] = dict(violation=True, confidence=.84)
    rows = [row(jev_conclusion=True, rewritten=True, violated_rules=list(results), jev_results=results),
            row(jev_conclusion=True, rewritten=True, violated_rules=['12. rule', '4. duplicate'],
                jev_results=results), row(jev_conclusion=True, jev_results=results),
            row(jev_conclusion=True, jev_results={'6. rule': dict(violation=True, confidence=.62)})]
    result = report(rows)
    rejected = result['rejected_by_rule']
    assert [r['rule'] for r in rejected] == [4, 12, 1, 2, 3, 5, 6, 7]
    assert rejected[0] == dict(rule=4, count=2, max_confidence=.84)
    assert result['below_threshold_by_rule'][0] == dict(rule=6, count=2, max_confidence=.62)
    assert result['items'][0]['rules'] == list(range(1, 13))
    text = jd.summary_text(result)
    assert '规则 4 ×2（置信度 0.84）, 规则 12 ×2（置信度 0.12）' in text
    assert '未打回按规则: 规则 6 ×2（最高 0.62）' in text
    missing = report([row(jev_conclusion=True, rewritten=True, violated_rules=['4. absent'])])
    assert jd.summary_text(missing).splitlines()[4] == '打回按规则: 规则 4 ×1'


def test_ignored_rows_and_physical_lines(tmp_path):
    rows = [row(hook=h) for h in ('pre_llm_call', 'jev_training', 'jev_shadow')]
    rows += [row(skipped=None), row(ts='naive'), row(ts='2026-11-26T03:00:00'), row(ts=None)]
    rows += [row(jev_training_status=s) for s in (None, 'pending', 'trained', 1)]
    path = write_log(tmp_path, rows + [row()])
    with path.open('a') as handle:
        handle.write('{bad\n[]\nnull\n')
    result = jd.build_report(jd.read_events(path), DAY)
    assert len(result['items']) == 1
    assert result['items'][0]['line_id'] == len(rows) + 1


@pytest.mark.parametrize('existing', [True, False])
def test_empty_and_missing_six_lines(tmp_path, capsys, existing):
    path = write_log(tmp_path, [row(ts='2026-11-25T00:00:00+00:00')]) if existing else tmp_path / 'missing'
    assert jd.main(['--log-path', str(path)], now=NOW) == 0
    assert capsys.readouterr().out == ZERO


def test_date_and_json_privacy(tmp_path, capsys):
    path = write_log(tmp_path, [row(), row(ts='2026-11-27T00:00:00+00:00')])
    assert jd.main(['--log-path', str(path), '--json'], now=NOW) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 7
    result = json.loads(lines[-1])
    assert result['date'] == '2026-11-26'
    assert result['log_path'] == str(path)
    assert set(result['items'][0]) == {'line_id', 'ts', 'category', 'rewritten', 'rules',
                                      'confidence', 'status', 'error'}
    assert 'private' not in json.dumps(result['items'])
    assert jd.main(['--log-path', str(path), '--date', '2026-11-27'], now=NOW) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 6
    assert lines[1] == '统计日: 2026-11-27 (Asia/Shanghai)'
    assert lines[2] == '判定: 1 条 | 打回: 0 次 (0.0%) | 重写失败放行: 0 条'


@pytest.mark.parametrize('value', ['2026-2-01', '2026-02-30', '20261126', 'bad'])
def test_bad_date(value):
    with pytest.raises(SystemExit) as exc:
        jd.main(['--date', value], now=NOW)
    assert exc.value.code == 2


def test_path_precedence(tmp_path, monkeypatch, capsys):
    home = tmp_path / 'home'
    (home / 'logs').mkdir(parents=True)
    default = home / 'logs' / 'language-check.jsonl'
    default.write_text(json.dumps(row()) + '\n')
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.delenv('LANGUAGE_CHECK_LOG_PATH', raising=False)
    jd.main(['--json'], now=NOW)
    assert json.loads(capsys.readouterr().out.splitlines()[-1])['log_path'] == str(default)
    override = write_log(tmp_path, [])
    monkeypatch.setenv('LANGUAGE_CHECK_LOG_PATH', str(override))
    jd.main([], now=NOW)
    assert capsys.readouterr().out == ZERO
    jd.main(['--log-path', str(default)], now=NOW)
    assert '判定: 1 条' in capsys.readouterr().out
    monkeypatch.delenv('HERMES_HOME')
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.delenv('LANGUAGE_CHECK_LOG_PATH')
    jd.main(['--json'], now=NOW)
    assert json.loads(capsys.readouterr().out.splitlines()[-1])['log_path'] == str(
        tmp_path / '.hermes' / 'logs' / 'language-check.jsonl')
