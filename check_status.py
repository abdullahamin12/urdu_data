import csv, os, json

for f in ['main/pipeline_output/m3_download_queue.csv',
          'main/pipeline_output/m3_queue_pc0.csv']:
    if os.path.exists(f):
        rows = list(csv.DictReader(open(f, encoding='utf-8')))
        ready = [r for r in rows if int(r.get('Pages_Downloaded',0)) > 0]
        print(f, ':', len(rows), 'total,', len(ready), 'with pages')
    else:
        print(f, ': NOT FOUND')

f2 = 'main/pipeline_output/m2_books_filtered.csv'
if os.path.exists(f2):
    rows = list(csv.DictReader(open(f2, encoding='utf-8')))
    print('m2_filtered:', len(rows), 'books')
else:
    print('m2_filtered: NOT FOUND')

cp = 'main/pipeline_output/checkpoint.json'
if os.path.exists(cp):
    done = json.load(open(cp))
    print('Checkpoint:', len(done.get('done',[])), 'books done')
else:
    print('Checkpoint: NOT FOUND')
