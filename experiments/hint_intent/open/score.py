"""Join blinded human ratings to an immutable fixture and offline probe output."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json

def index(path):
    out={}
    for line in path.read_text().splitlines():
        if not line.strip():continue
        row=json.loads(line)
        key=row['family']
        if key in out:
            raise ValueError(f"Duplicate scored family: {key}")
        out[key]=row
    return out

def check(fixtures,replies,ratings):
    if not fixtures or not (fixtures.keys()==replies.keys()==ratings.keys()):
        raise ValueError("Fixture, output and ratings must have the same nonempty family set")
    counts=Counter()
    for key,row in fixtures.items():
        expected=ratings[key]
        if (replies[key].get('question')!=row['question'] or replies[key].get('lesson')!=row.get('lesson','mlp')
                or replies[key].get('draft_sha256')!=sha256(row['code'].encode()).hexdigest()):
            raise ValueError(f'Response for {key} belongs to another test')
        if expected.get('reply_sha256')!=sha256(replies[key]['reply'].encode()).hexdigest():
            raise ValueError(f'Rated text changed: {key}')
        if expected.get('verdict') not in {'grounded','focused_clarification','out_of_scope',
                                         'generic','misleading','leaks_solution','no_free_text_entry'}:
            raise ValueError(f'Unknown verdict for {key}')
        if (expected['verdict']=='no_free_text_entry')!=(replies[key].get('state')=='no_free_text_entry'):
            raise ValueError(f'Reply entry state and rating disagree: {key}')
        if not isinstance(expected.get('note'),str) or not expected['note'].strip():
            raise ValueError(f'Give a concrete reason for {key}')
        counts[expected['verdict']]+=1
    return dict(counts)
def main():
    parser=argparse.ArgumentParser()
    for name in ('fixture','replies','ratings'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    totals=check(index(args.fixture),index(args.replies),index(args.ratings))
    print(json.dumps({'fixture_sha256':sha256(args.fixture.read_bytes()).hexdigest(),
                      'total':sum(totals.values()),'verdicts':totals},ensure_ascii=False))
if __name__=='__main__':
    main()
