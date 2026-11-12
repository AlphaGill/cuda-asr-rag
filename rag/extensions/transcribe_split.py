"""Transcribe a split once with the coursework ASR and cache transcripts plus ASR latency.

Writes JSONL rows {"query_id", "transcript", "asr_ms", "audio_seconds"}, compatible with the
transcript cache read by scripts/evaluate_rag.py and extensions/migration. Resumable: query IDs
already present in the output are skipped. ASR model loading is excluded from asr_ms.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import argparse
import json
import time
from src.asr_adapter import ASRAdapter
from src.data import CourseData


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['practice', 'dev'], required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--query-id', default=None, help='Transcribe only this query (e.g. for a demo)')
    args = ap.parse_args()
    data_dir = ROOT / 'data/rag_corpus'
    data = CourseData(data_dir)
    done = set()
    if args.output.exists():
        done = {json.loads(l)['query_id'] for l in args.output.open() if l.strip()}
    items = [it for it in data.audio_items(args.split) if it['query_id'] not in done]
    if args.query_id:
        items = [it for it in items if it['query_id'] == args.query_id]
    print(f'{len(done)} cached, {len(items)} to transcribe', flush=True)
    asr = ASRAdapter()
    t0 = time.perf_counter()
    asr.prepare()
    print(f'ASR load: {time.perf_counter() - t0:.1f} s', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('a', encoding='utf-8') as f:
        for i, item in enumerate(items, 1):
            t = time.perf_counter()
            text = asr.transcribe(data_dir / item['audio_file'])
            ms = (time.perf_counter() - t) * 1000.0
            f.write(json.dumps({'query_id': item['query_id'], 'transcript': text, 'asr_ms': ms,
                                'audio_seconds': item.get('duration_seconds')}, ensure_ascii=False) + '\n')
            f.flush()
            print(f'[{i}/{len(items)}] {item["query_id"]} {ms:.0f} ms | {text}', flush=True)


if __name__ == '__main__':
    main()
