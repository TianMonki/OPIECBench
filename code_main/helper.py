import os, sys
from collections import defaultdict

import numpy as np, json
from nltk.tokenize import word_tokenize
import pathlib
import heapq
from sklearn.metrics.pairwise import cosine_similarity


def checkFile(filename):
    return pathlib.Path(filename).is_file()


def invertDic(my_map, struct='o2o'):
    inv_map = {}

    if struct == 'o2o':
        for k, v in my_map.items():
            inv_map[v] = k

    elif struct == 'm2o':
        for k, v in my_map.items():
            inv_map[v] = inv_map.get(v, [])
            inv_map[v].append(k)

    elif struct == 'm2ol':
        for k, v in my_map.items():
            for ele in v:
                inv_map[ele] = inv_map.get(ele, [])
                inv_map[ele].append(k)

    elif struct == 'm2os':
        for k, v in my_map.items():
            for ele in v:
                inv_map[ele] = inv_map.get(ele, set())
                inv_map[ele].add(k)

    elif struct == 'ml2o':
        for k, v in my_map.items():
            for ele in v:
                inv_map[ele] = inv_map.get(ele, [])
                inv_map[ele] = k
    return inv_map


def getEmbeddings(model, phr_list, embed_dims):
    embed_list = []
    all_num, oov_num, oov_rate = 0, 0, 0
    for phr in phr_list:
        if phr in model.vocab:
            embed_list.append(model.word_vec(phr))
            all_num += 1
        else:
            vec = np.zeros(embed_dims, np.float32)
            wrds = word_tokenize(phr)
            for wrd in wrds:
                all_num += 1
                if wrd in model.vocab:
                    vec += model.word_vec(wrd)
                else:
                    vec += np.random.randn(embed_dims)
                    oov_num += 1
            if len(wrds) == 0:
                embed_list.append(vec / 10000)
            else:
                embed_list.append(vec / len(wrds))
    oov_rate = oov_num / all_num
    print('oov rate:', oov_rate, 'oov num:', oov_num, 'all num:', all_num)
    return np.array(embed_list)


def getTopk(embedding, k):
    max_topks, cosines = [], []
    embedding = np.array(embedding)
    for i in range(len(embedding)):
        target_embedding = embedding[i].reshape(1, -1)
        cos_sim = cosine_similarity(embedding, target_embedding)
        cos_sim = cos_sim.tolist()
        cosines.append(cos_sim)

        max_topk = list(map(cos_sim.index, heapq.nlargest(k + 1, cos_sim)))
        max_topk.remove(i)
        max_topks.append(max_topk)

    return max_topks, cosines


def merge_dicts(dict1, dict2, intersection_seed, union_seed):
    all_result = dict()
    intersection_result = dict()
    union_result = dict()
    for k, v in dict1.items():
        all_result[k] = (v[0] + dict2[k][0]) / 2

    for i in intersection_seed:
        intersection_result[i] = all_result[i]
    for j in union_seed:
        union_result[j] = all_result[j]

    return all_result, intersection_result, union_result


def merge_cls(seed_pairs, cls2trp):
    num_classes = len(cls2trp)

    graph = defaultdict(list)
    for u, v in seed_pairs:
        if 0 <= u < num_classes and 0 <= v < num_classes:
            graph[u].append(v)
            graph[v].append(u)

    visited = set()
    all_cls_groups = []
    merged_trp_data = []

    for i in range(num_classes):
        if i not in visited:
            current_group_ids = []
            current_trps = []

            stack = [i]
            visited.add(i)

            while stack:
                node = stack.pop()
                current_group_ids.append(node)
                current_trps.extend(cls2trp[node])

                for neighbor in graph[node]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        stack.append(neighbor)

            all_cls_groups.append(tuple(sorted(current_group_ids)))
            merged_trp_data.append(sorted(current_trps))

    return merged_trp_data, all_cls_groups

def process_duplicates(str_list):
    count_dict = {}
    for s in str_list:
        count_dict[s] = count_dict.get(s, 0) + 1
    index_dict = {}
    result = []
    for s in str_list:
        if count_dict[s] > 1:
            current_index = index_dict.get(s, 0)
            result.append(f"{s}  {current_index}")
            index_dict[s] = current_index + 1
        else:
            result.append(s)
    return result
