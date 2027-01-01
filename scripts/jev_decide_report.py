#!/usr/bin/env python3
"""Read-only daily Jev rejection report from JSONL; standard library only."""
import argparse
from datetime import UTC, date, datetime, timedelta
import json
import math
import os
from pathlib import Path
import re
from zoneinfo import ZoneInfo

REPORT_TZ = ZoneInfo('Asia/Shanghai')
ANOMALIES = ('decide_timeout', 'decide_error', 'decide_unconfigured', 'decide_other')


def read_events(path):
    try:
        handle = path.open(encoding='utf-8')
    except FileNotFoundError:
        return
    with handle:
        for line_id, line in enumerate(handle, 1):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                yield line_id, event


def classify(event):
    if event.get('jev_training_status') != 'decided' or type(event.get('jev_conclusion')) is not bool:
        return 'anomaly'
    if not event['jev_conclusion']:
        return 'compliant'
    if event.get('rewritten') is True or event.get('error'):
        return 'rejected'
    return 'below_threshold'


def rule_entries(event, category):
    results = event.get('jev_results')
    results = results if isinstance(results, dict) else {}
    texts = event.get('violated_rules', []) if category == 'rejected' else (
        [text for text, entry in results.items()
         if isinstance(entry, dict) and entry.get('violation') is True]
        if category == 'below_threshold' else [])
    entries = {}
    for text in texts if isinstance(texts, list) else []:
        match = re.match(r'^(\d+)\.', text) if isinstance(text, str) else None
        if not match:
            continue
        number = int(match[1])
        entry = results.get(text)
        confidence = entry.get('confidence') if isinstance(entry, dict) else None
        if type(confidence) not in (int, float) or not math.isfinite(confidence):
            confidence = None
        previous = entries.get(number)
        entries[number] = max(previous, confidence) if previous is not None and confidence is not None else (
            previous if confidence is None else confidence)
    return entries


def aggregate_rules(totals, entries):
    for number, confidence in entries.items():
        entry = totals.setdefault(number, dict(rule=number, count=0, max_confidence=None))
        entry['count'] += 1
        if confidence is not None:
            old = entry['max_confidence']
            entry['max_confidence'] = confidence if old is None else max(old, confidence)


def build_report(events, day, log_path=''):
    counts = dict(judged=0, rejected=0, rewrite_failed=0, below_threshold=0, compliant=0,
                  anomalies=dict.fromkeys(ANOMALIES, 0), anomaly_total=0)
    report = dict(date=day.isoformat(), tz=REPORT_TZ.key, log_path=str(log_path), counts=counts,
                  rejected_by_rule=[], below_threshold_by_rule=[], items=[])
    totals = {'rejected': {}, 'below_threshold': {}}
    for line_id, event in events:
        status = event.get('jev_training_status')
        if ('skipped' in event or event.get('hook') in ('pre_llm_call', 'jev_training', 'jev_shadow')
                or not isinstance(status, str) or not status.startswith('decide')):
            continue
        try:
            stamp = datetime.fromisoformat(event.get('ts'))
        except (TypeError, ValueError):
            continue
        if stamp.utcoffset() is None or stamp.astimezone(REPORT_TZ).date() != day:
            continue
        category = classify(event)
        if category == 'anomaly':
            counts['anomalies'][status if status in ANOMALIES else 'decide_other'] += 1
            counts['anomaly_total'] += 1
        else:
            counts['judged'] += 1
            counts[category] += 1
            if category == 'rejected' and event.get('rewritten') is not True:
                counts['rewrite_failed'] += 1
        entries = rule_entries(event, category)
        if category in totals:
            aggregate_rules(totals[category], entries)
        error = event.get('error') or event.get('jev_error')
        report['items'].append(dict(line_id=line_id, ts=event['ts'], category=category,
            rewritten=event.get('rewritten') is True, rules=sorted(entries),
            confidence=event.get('jev_overall_confidence'), status=status,
            error=str(error).split(':', 1)[0] if error else None))
    for category, rules in totals.items():
        report[category + '_by_rule'] = sorted(rules.values(), key=lambda r: (-r['count'], r['rule']))[:8]
    return report


def format_rules(entries, label):
    return ', '.join(f"规则 {r['rule']} ×{r['count']}" + (
        f"（{label} {r['max_confidence']:.2f}）" if r['max_confidence'] is not None else '')
        for r in entries) or '无'


def summary_text(report):
    c = report['counts']
    percentage = f" ({c['rejected'] / c['judged']:.1%})" if c['judged'] else ''
    return '\n'.join([
        'Jev 打回日报', f"统计日: {report['date']} ({report['tz']})",
        f"判定: {c['judged']} 条 | 打回: {c['rejected']} 次{percentage} | 重写失败放行: {c['rewrite_failed']} 条",
        f"判违规未打回: {c['below_threshold']} 条 | Jev 异常放行: {c['anomaly_total']} 条",
        '打回按规则: ' + format_rules(report['rejected_by_rule'], '置信度'),
        '未打回按规则: ' + format_rules(report['below_threshold_by_rule'], '最高'),
    ])


def parse_date(value):
    try:
        if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
            raise ValueError
        return date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError('expected YYYY-MM-DD') from None


def main(argv=None, now=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log-path', type=Path)
    parser.add_argument('--date', type=parse_date)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args(argv)
    home = Path(os.environ.get('HERMES_HOME', '~/.hermes')).expanduser()
    path = (args.log_path or Path(os.environ.get('LANGUAGE_CHECK_LOG_PATH') or
                                 home / 'logs' / 'language-check.jsonl')).expanduser()
    day = args.date or ((now or datetime.now(UTC)).astimezone(REPORT_TZ).date() - timedelta(days=1))
    report = build_report(read_events(path), day, path)
    print(summary_text(report))
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
