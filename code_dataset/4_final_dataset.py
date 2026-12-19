import fastavro
from avro.datafile import DataFileReader
from avro.io import DatumReader
import numpy as np
import pathlib
import pickle
import pdb
import time
import json
import argparse
import os

all_file_num = 7789
all_triple_num = 0
AVRO_SCHEMA_FILE = "../OPIEC-master/avroschema/TripleLinked.avsc"
AVRO_FILE_PART = "../OPIEC-Linked/OPIEC-Linked-triples-Final/part-r-0"

FILE_PART = str()
SUFFIX = ".avro"

with open(AVRO_SCHEMA_FILE, 'r') as f:
    schema = json.load(f)
parser = argparse.ArgumentParser(description='Materialize a final OPIEC benchmark dataset')
parser.add_argument('dataset', choices=['name_ambi', 'ent_multi'],
                    help='name_ambi=OPIEC-Poly; ent_multi=OPIEC-Syno')
args = parser.parse_args()

dataset_config = {
    'name_ambi': (
        '../file/third_filtration_name_ambi/name_ambi_trpids',
        '../data/name_ambi/OPIEC_name_ambi_triples',
    ),
    'ent_multi': (
        '../file/third_filtration_ent_multi/ent_multi_trpids',
        '../data/ent_multi/OPIEC_ent_multi_triples',
    ),
}
filename_final_trpid, filename1 = dataset_config[args.dataset]
os.makedirs(os.path.dirname(filename1), exist_ok=True)

pass_filtration_triple_id = pickle.load(open(filename_final_trpid, 'rb'))
pass_filtration_triple_id = set(pass_filtration_triple_id)
print('pass_filtration_triple_id:', type(pass_filtration_triple_id),
      len(pass_filtration_triple_id))
pass_triple_id = len(pass_filtration_triple_id)
print('pass_triple_id:', pass_triple_id)
print()

OPIEC_dataset = []
if not pathlib.Path(filename1).is_file():
    print('generate OPIEC_dataset :', filename1)
    sub_list = set()
    for FILE_NUM in range(all_file_num):
        if FILE_NUM < 1000:
            if FILE_NUM < 100:
                if FILE_NUM < 10:
                    FILE_PART = str(str(0) + str(0) + str(0) + str(FILE_NUM))
                else:
                    FILE_PART = str(str(0) + str(0) + str(FILE_NUM))
            else:
                FILE_PART = str(str(0) + str(FILE_NUM))
        else:
            FILE_PART = str(FILE_NUM)
        AVRO_FILE = AVRO_FILE_PART + FILE_PART + SUFFIX
        print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
        print('FILE_NUM:', FILE_NUM, 'FILE_PART:', FILE_PART, 'AVRO_FILE:', AVRO_FILE)
        reader = DataFileReader(open(AVRO_FILE, "rb"), DatumReader())
        for triple_origin in reader:
            trp_id = triple_origin['triple_id']
            if trp_id in pass_filtration_triple_id:
                OPIEC_dataset.append(triple_origin)
        reader.close()
    pickle.dump(OPIEC_dataset, open(filename1, 'wb'))
else:
    print('load OPIEC_dataset ... ')
    OPIEC_dataset = pickle.load(open(filename1, 'rb'))

print('OPIEC_dataset: ', type(OPIEC_dataset), len(OPIEC_dataset))
sub_set = set()
uni_ent = set()
for triple in OPIEC_dataset:
    sub, rel, obj = triple['triple'][0], triple['triple'][1], triple['triple'][2]
    uni_ent.add(triple['subject_wiki_link'])
    sub_set.add(sub)
print(len(sub_set))
print(len(uni_ent))
