import gensim, itertools, pickle, time, numpy
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, homogeneity_completeness_v_measure
from test_performance import *
from train_embedding_model import Train_Embedding_Model, pair2triples
from model_Bert import *
from metrics import *
import os, math
import collections

def get_seed_pair_list_strict(embedding, k):
    sub_len = len(embedding)
    topks = getTopk(embedding, k)
    seed_pair_list_uni = set()
    seed_pair_list = set()
    for i in range(sub_len):
        for j in range(k):
            pair = (i, topks[i][j])
            if i < topks[i][j]:
                pair_uni = (i, topks[i][j])
            else:
                pair_uni = (topks[i][j], i)
            seed_pair_list.add(pair)
            seed_pair_list_uni.add(pair_uni)

        for sub in range(i + 1, sub_len):
            seed_pair = (i, sub)

    res_set = set()
    for t in seed_pair_list:
        a, b = t
        target = (b, a)
        if target in seed_pair_list:
            if a < b:
                res_set.add(t)

    seed_pair_both = sorted(list(res_set))
    seed_pair_list = sorted(list(seed_pair_list))
    seed_pair_list_uni = sorted(list(seed_pair_list_uni))

    return seed_pair_both, seed_pair_list_uni

def get_seed_pair_list(embedding, k):
    sub_len = len(embedding)
    topks = getTopk(embedding, k)
    seed_pair_list_uni = set()
    seed_pair_list = set()
    for i in range(sub_len):
        for j in range(k):
            pair = (i, topks[i][j])
            if i < topks[i][j]:
                pair_uni = (i, topks[i][j])
            else:
                pair_uni = (topks[i][j], i)
            seed_pair_list.add(pair)
            seed_pair_list_uni.add(pair_uni)

        for sub in range(i + 1, sub_len):
            seed_pair = (i, sub)

    seed_pair_list = sorted(list(seed_pair_list))
    seed_pair_list_uni = sorted(list(seed_pair_list_uni))

    return seed_pair_list, seed_pair_list_uni

class Embeddings(object):
    def __init__(self, params, side_info, true_ent2clust, true_clust2ent, sub_uni2triple_dict=None, triple_list=None):
        self.p = params
        self.side_info = side_info
        self.true_ent2clust, self.true_clust2ent = true_ent2clust, true_clust2ent
        self.sub_uni2triple_dict = sub_uni2triple_dict
        self.triples_list = triple_list
        self.bert_model = None
        self.iter = 0
        self.threshold = 0.5
        self.clust_bert_embedding = None
        self.entity_embedding = None
        self.new_trp_List = []

    def get_tri_assignments(self, cluster_list):
        assignments = [0] * len(self.side_info.trpIds)
        for idx, trp_id_list in enumerate(cluster_list):
            for tid in trp_id_list:
                assignments[tid] = idx
        return assignments

    def test_sec(self):
        print(f"\n>>> [Stage 2] 开始动态合并测试 (基准 iter: {self.iter})")


        self.cls_param = ('k', 4050)

        folder2 = 'multi_view/semantic_view_' + str(self.iter)
        folder_path = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/'
        if not os.path.exists(folder_path): os.makedirs(folder_path)

        fname_base_embed = folder_path + 'name_cls_seq_embed' + str(self.threshold)
        if os.path.exists(fname_base_embed):
            name_cls_seq_embed = pickle.load(open(fname_base_embed, 'rb'))
            self.clust_bert_embedding = np.array(
                [sub_v for v in name_cls_seq_embed.values() for sub_v in v.values()]).squeeze(1)

        fname_obj_emb = folder_path + 'obj_seq_embedding' + str(self.threshold)
        fname_ent_list = folder_path + 'new_ent_list' + str(self.threshold)
        fname_rel_emb = folder_path + 'rel_seq_embedding' + str(self.threshold)
        if not os.path.exists(fname_obj_emb) or not os.path.exists(fname_rel_emb):
            print("正在构建对象/关系序列...")
            self.obj_seq, self.rel_seq = {}, {}
            new_obj_list = []
            for name in self.side_info.obj_list:
                if name not in self.side_info.sub_list:
                    tids = self.side_info.ent2triple_id_list[name]
                    val_list = [name]
                    for tid in tids: val_list.extend(['[TRI]', self.side_info.triple_List[tid]])
                    self.obj_seq[name] = ' '.join((' '.join(val_list)).split()[0:512])
                    new_obj_list.append(name)

            self.obj_seq_embedding = self.bert_model.encode_list(list(self.obj_seq.values()))
            self.new_ent_List = self.new_sub_list + new_obj_list
            pickle.dump(self.obj_seq_embedding, open(fname_obj_emb, 'wb'))
            pickle.dump(self.new_ent_List, open(fname_ent_list, 'wb'))

            for rel in self.side_info.rel_list:
                obj_triple_id_list = self.side_info.rel2triple_id_list[rel]
                val_list = []
                val_list.append(rel)
                for id in obj_triple_id_list:
                    sub_id, rel_id, obj_id = self.side_info.trpIds[id]
                    sub, rel, obj = self.side_info.ent_list[sub_id], self.side_info.rel_list[rel_id], \
                                    self.side_info.ent_list[obj_id]
                    val_list.append('[TRI]')
                    val_list.append(self.side_info.triple_List[id])

                self.rel_seq[rel] = ' '.join((' '.join(val_list)).split()[0:512])
            self.rel_seq_embedding = self.bert_model.encode_list(list(self.rel_seq.values()))
            pickle.dump(self.rel_seq_embedding, open(fname_rel_emb, 'wb'))

        else:
            self.obj_seq_embedding = pickle.load(open(fname_obj_emb, 'rb'))
            self.new_ent_List = pickle.load(open(fname_ent_list, 'rb'))
            self.rel_seq_embedding = pickle.load(open(fname_rel_emb, 'rb'))

        self.crawl_ent_list = []
        for cls in self.cluster_res:
            if cls:
                trp_id = self.side_info.trpIds[cls[0]]
                self.crawl_ent_list.append(self.side_info.ent_list[trp_id[0]])
        self.crawl_ent_list += self.new_ent_List[len(self.cluster_res):]

        model_w2v = gensim.models.KeyedVectors.load_word2vec_format(self.p.embed_loc, binary=False)
        clean_rel_list = [rel.split('|')[0] for rel in self.side_info.rel_list]
        E_init = getEmbeddings(model_w2v, self.crawl_ent_list, self.p.embed_dims)
        R_init = getEmbeddings(model_w2v, clean_rel_list, self.p.embed_dims)
        self.R_init = R_init

        TEM = Train_Embedding_Model(self.p, self.side_info, E_init, R_init)

        new_trpIds = []
        for trp in self.new_trp_List:
            if trp[0] in self.new_sub_list and trp[2] in self.new_ent_List:
                new_trpIds.append((self.new_sub_list.index(trp[0]),
                                   self.side_info.rel_list.index(trp[1]),
                                   self.new_ent_List.index(trp[2])))
        self.entity_embedding, self.relation_embedding = TEM.train(new_trpIds, self.crawl_ent_list)
        self.name_seq_embedding = self.entity_embedding[0:len(self.cluster_res)]

        self.ent_embedding_unity = np.concatenate(
            (np.array(self.clust_bert_embedding), self.name_seq_embedding),
            axis=1)
        cluster_result(self.p, self.side_info, self.ent_embedding_unity, None,
                       self.cls_param, self.true_ent2clust,
                       self.true_clust2ent, self.cluster_res, mode='unity')
        current_cluster_res = [list(c) for c in self.cluster_res]
        current_cluster_res_sub = [list(c) for c in self.cluster_res_sub]
        current_clust_bert_embedding = self.clust_bert_embedding
        current_name_seq_embedding = self.entity_embedding[0:len(self.cluster_res)]
        current_crawl_ent_list = list(self.crawl_ent_list)

        last_triple_res = [0] * len(self.side_info.trpIds)
        for i, trp_group in enumerate(current_cluster_res_sub):
            for tid in trp_group:
                last_triple_res[tid] = i

        current_k = 1
        num_dynamic_merges = 10

        for r in range(num_dynamic_merges):
            print(f"\n===== 动态合并轮次 {r + 1} (k={current_k}) =====")

            _, rel_seed = get_seed_pair_list(current_name_seq_embedding, current_k)
            _, sem_seed = get_seed_pair_list(current_clust_bert_embedding, current_k)
            intersection_seed = list(set(rel_seed).intersection(set(sem_seed)))[::2]

            print("intersection_seed len", len(intersection_seed))
            merge_cls_res, cls_m = merge_cls(intersection_seed, current_cluster_res)
            merge_cls_res_sub, _ = merge_cls(intersection_seed, current_cluster_res_sub)

            current_cluster_res = merge_cls_res
            current_cluster_res_sub = merge_cls_res_sub

            merge_seqs = []
            for i in range(len(current_cluster_res)):
                tmp = []
                if current_cluster_res[i]:
                    for old_idx in cls_m[i]:
                        tmp.append(current_crawl_ent_list[old_idx])
                        tmp.append('[TRI]')
                        for tid in current_cluster_res[i]:
                            tmp.append(self.side_info.triple_List[tid])
                            tmp.append('[TRI]')
                    merge_seqs.append(' '.join((' '.join(tmp)).split()))

            if merge_seqs:
                current_clust_bert_embedding = self.bert_model.encode_list(merge_seqs)

            merge_crawl_ent_list = []
            for cls in current_cluster_res:
                if cls:
                    trp = self.side_info.trpIds[cls[0]]
                    sub = self.side_info.ent_list[trp[0]]
                    merge_crawl_ent_list.append(sub)

            merge_crawl_ent_list += self.new_ent_List[len(self.cluster_res):]
            current_crawl_ent_list = merge_crawl_ent_list

            idx_1_map = collections.defaultdict(list)
            idx_2_map = collections.defaultdict(list)

            for cls_idx, trp_list in enumerate(current_cluster_res_sub):
                for tid in trp_list: idx_1_map[tid].append(cls_idx)

            for cls_idx, trp_list in enumerate(current_cluster_res):
                for tid in trp_list: idx_2_map[tid].append(cls_idx)

            merge_trpIds = [[0, 0, 0] for _ in range(len(self.side_info.trpIds))]

            for i in range(len(self.side_info.trpIds)):
                trp = self.side_info.trpIds[i]
                merge_trpIds[i][1] = trp[1]

                idx_1 = idx_1_map[i]
                if idx_1: merge_trpIds[i][0] = idx_1[0]

                idx_2 = idx_2_map[i]
                idx_pure_obj = list(set(idx_2) - set(idx_1))

                if idx_pure_obj:
                    merge_trpIds[i][2] = idx_pure_obj[0]
                else:
                    obj_name = self.side_info.ent_list[trp[2]]
                    if obj_name in merge_crawl_ent_list:
                        merge_trpIds[i][2] = merge_crawl_ent_list.index(obj_name)

            merge_trpIds = [tuple(t) for t in merge_trpIds]

            merge_E_init = getEmbeddings(model_w2v, merge_crawl_ent_list, self.p.embed_dims)

            print(f'第{r + 1}次训练TransE嵌入...')
            merge_TEM = Train_Embedding_Model(self.p, self.side_info, merge_E_init, self.R_init)

            self.entity_embedding, self.relation_embedding = merge_TEM.train(merge_trpIds, merge_crawl_ent_list)
            current_name_seq_embedding = self.entity_embedding[0:len(current_cluster_res)]


            self.ent_embedding_unity = np.concatenate(
                (np.array(current_clust_bert_embedding), current_name_seq_embedding),
                axis=1)

            print('name-seq')
            if np.array_equal(np.array(current_clust_bert_embedding), current_name_seq_embedding):
                print('................................................................')

            cluster_result(
                self.p,
                self.side_info,
                current_clust_bert_embedding,
                None,
                ('k', 4050),
                self.true_ent2clust,
                self.true_clust2ent,
                current_cluster_res_sub,
                mode='name-seq'
            )

            print('TransE')
            cluster_result(
                self.p,
                self.side_info,
                current_name_seq_embedding,
                None,
                ('k', 4050),
                self.true_ent2clust,
                self.true_clust2ent,
                current_cluster_res_sub,
                mode='crawl'
            )

            print('Unity')
            cluster_result(
                self.p,
                self.side_info,
                self.ent_embedding_unity,
                None,
                ('k', 4050),
                self.true_ent2clust,
                self.true_clust2ent,
                current_cluster_res_sub,
                mode='unity'
            )

            current_triple_res = [0] * len(self.side_info.trpIds)
            for i, trp_group in enumerate(current_cluster_res_sub):
                for tid in trp_group:
                    current_triple_res[tid] = i

            current_ari_val = adjusted_rand_score(last_triple_res, current_triple_res)
            if r > 0:
                change_rate = abs(current_ari_val - last_ari) / (last_ari + 1e-9)
                print(f"[收敛判定] 当前与上轮ARI: {current_ari_val:.4f}, 变化率: {change_rate:.2%}")

                if change_rate <= 0.001:
                    print(f"!!! 阶段二收敛 (变化率 < 1%)，停止于 iter = {r}")
                    break
                last_ari = current_ari_val
            else:
                last_ari = current_ari_val

            print(f"ARI.{current_ari_val:.4f}:")

            if current_ari_val >= 0.999:
                delta_k = 3
            else:
                delta_k = math.floor(-math.log10(1 - current_ari_val))
            print('delta_k', delta_k)
            current_k += delta_k

            last_triple_res = list(current_triple_res)

    def get_seed(self, rate):
        show_memory = False
        if show_memory:
            print('show_memory:', show_memory)
            import tracemalloc
            tracemalloc.start(25)

        clean_ent_list, clean_rel_list, clean_sub_list = [], [], []
        for index in range(len(self.side_info.ent_list)):
            clean_ent = self.side_info.ent_list[index].split('|')[0]
            if clean_ent in self.side_info.sub_list:
                clean_sub_list.append(clean_ent)
            clean_ent_list.append(clean_ent)
        for rel in self.side_info.rel_list: clean_rel_list.append(rel.split('|')[0])
        print('clean_ent_list:', type(clean_ent_list), len(clean_ent_list))
        print('clean_rel_list:', type(clean_rel_list), len(clean_rel_list))

        folder1 = 'multi_view/context_view_' + str(self.iter)
        print('folder:', folder1)
        folder_to_make = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder1 + '/'
        if not os.path.exists(folder_to_make):
            os.makedirs(folder_to_make)
        folder2 = 'multi_view/semantic_view_' + str(self.iter)
        folder_to_make = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/'
        if not os.path.exists(folder_to_make):
            os.makedirs(folder_to_make)
        print('self.p.input:', self.p.input)

        self.trp_text_dict = {}
        trp_ctxt_dict = {}
        trp_only_ctxt_dict = {}
        self.new_trp_List = []
        for id in self.side_info.trpIds:
            sub, rel, obj = self.side_info.ent_list[id[0]], self.side_info.rel_list[id[1]], self.side_info.ent_list[
                id[2]]
            self.new_trp_List.append([sub, rel, obj])
        for sub in self.side_info.sub_list:
            self.trp_text_dict[sub] = {}
            trp_ctxt_dict[sub] = {}
            trp_only_ctxt_dict[sub] = {}
            for i in self.side_info.sub2triple_id_list[sub]:
                id = self.side_info.trpIds[i]
                sub_t, rel, obj = self.side_info.sub_list[id[0]], self.side_info.rel_list[id[1]], \
                                  self.side_info.ent_list[
                                      id[2]]
                self.trp_text_dict[sub][i] = sub_t + ' ' + rel + ' ' + obj
                trp_only_ctxt_dict[sub][i] = self.side_info.sentence_List[i]
                trp_ctxt_dict[sub][i] = sub_t + ' ' + rel + ' ' + obj + '[SEP]' + self.side_info.sentence_List[i]

        self.ent_link_desc = pickle.load(open('../data/ent_link/' + self.p.dataset + '_ent_link', 'rb'))
        if self.p.use_semantic and self.p.use_BERT:
            fname1 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder1 + '/bert_tri_embedding'
            fname2 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder1 + '/desc_embed_dict'
            fname3 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder1 + '/bert_tri_ctxt_embed_dict'
            if not checkFile(fname1):
                desc_embed_dict = self.bert_model.encode(self.ent_link_desc)
                bert_tri_embedding = self.bert_model.encode(self.trp_text_dict)
                bert_tri_ctxt_embed_dict = self.bert_model.encode(trp_ctxt_dict)
                pickle.dump(bert_tri_embedding, open(fname1, 'wb'))
                pickle.dump(desc_embed_dict, open(fname2, 'wb'))
                pickle.dump(bert_tri_ctxt_embed_dict, open(fname3, 'wb'))
            else:
                print('load Bert embeddings')
                bert_tri_embedding = pickle.load(open(fname1, 'rb'))
                desc_embed_dict = pickle.load(open(fname2, 'rb'))
                bert_tri_ctxt_embed_dict = pickle.load(open(fname3, 'rb'))

        fname1 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/name_cls_seq_embed' + str(
            self.threshold)
        fname2 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/new_triple_List' + str(
            self.threshold)
        fname3 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/name_cluster_seq' + str(
            self.threshold)
        fname4 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/cluster_res' + str(
            self.threshold)
        fname5 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/ambi_name2triple_id' + str(
            self.threshold)
        fname6 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/obj_seq' + str(
            self.threshold)
        fname7 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/rel_seq' + str(
            self.threshold)
        fname8 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/rel_seq_embedding' + str(
            self.threshold)
        fname9 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/obj_seq_embedding' + str(
            self.threshold)
        fname10 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/new_sub_list' + str(
            self.threshold)
        fname11 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/new_ent_list' + str(
            self.threshold)
        fname12 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/cluster_res_sub' + str(
            self.threshold)
        true_link_ratio_uni = 0

        tri_ctxt_list = [pair[1][0] for pair in sorted(
            ((num, emb) for inner_dict in bert_tri_ctxt_embed_dict.values() for num, emb in inner_dict.items()),
            key=lambda x: x[0]
        )]

        if not checkFile(fname1) or not checkFile(fname5):
            print(self.threshold)
            self.cluster_res = []
            self.cluster_res_sub = []
            self.new_sub_list = []
            self.ambi_name2triple_id = {}
            self.name_cluster_seq = {}
            single_num = 0
            sub_obj_triple = 0
            for name in self.side_info.sub_list:
                self.name_cluster_seq[name] = {}
                triple_id_list = self.side_info.ent2triple_id_list[name]
                if len(triple_id_list) == 1:
                    val_list = []
                    val_list.append(name)
                    single_num += 1
                    triple_id = self.side_info.trpIds[triple_id_list[0]]
                    self.cluster_res.append(triple_id_list)
                    self.cluster_res_sub.append(triple_id_list)
                    self.ambi_name2triple_id[name] = triple_id_list
                    sub, rel, obj = self.side_info.ent_list[triple_id[0]], self.side_info.rel_list[triple_id[1]], \
                                    self.side_info.ent_list[triple_id[2]]
                    val_list.append('[TRI]')
                    val_list.append(self.side_info.triple_List[triple_id_list[0]])
                    self.new_sub_list.append(name)
                    self.name_cluster_seq[name][name] = ''.join(val_list)
                else:
                        name_tri_embed_list = [tri_ctxt_list[id] for id in triple_id_list]
                        cluster_predict = cluster_result(self.p, self.side_info, name_tri_embed_list, None,
                                                         ('threshold', self.threshold),
                                                         self.true_ent2clust,
                                                         self.true_clust2ent, None, mode='name-single')
                        clusters = [[] for i in range(max(cluster_predict) + 1)]
                        for i in range(len(cluster_predict)):
                            clusters[cluster_predict[i]].append(triple_id_list[i])
                        for i, cluster in enumerate(clusters):
                            val_list = []
                            val_list.append(name)
                            self.cluster_res.append(cluster)
                            sub_cluster = [id for id in cluster if id in self.side_info.sub2triple_id_list[name]]
                            self.cluster_res_sub.append(sub_cluster)
                            self.ambi_name2triple_id[name + "  " + str(i)] = cluster
                            for id in cluster:
                                sub_id, rel_id, obj_id = self.side_info.trpIds[id]
                                sub, rel, obj = self.side_info.ent_list[sub_id], self.side_info.rel_list[rel_id], \
                                                self.side_info.ent_list[obj_id]
                                val_list.append('[TRI]')
                                val_list.append(self.side_info.triple_List[id])
                                if name == sub:
                                    self.new_trp_List[id][0] = name + "  " + str(i)
                                    if name == obj:
                                        self.new_trp_List[id][2] = name + "  " + str(i)
                                        sub_obj_triple += 1
                                elif name == obj:
                                    self.new_trp_List[id][2] = name + "  " + str(i)
                            self.new_sub_list.append(name + "  " + str(i))
                            self.name_cluster_seq[name][name + "  " + str(i)] = ' '.join(
                                (' '.join(val_list)).split()[0:512])

            print(single_num, sub_obj_triple)
            pickle.dump(self.new_trp_List, open(fname2, 'wb'))
            pickle.dump(self.name_cluster_seq, open(fname3, 'wb'))
            pickle.dump(self.cluster_res, open(fname4, 'wb'))
            pickle.dump(self.cluster_res_sub, open(fname12, 'wb'))
            pickle.dump(self.ambi_name2triple_id, open(fname5, 'wb'))

            name_cls_seq_embed = self.bert_model.encode(self.name_cluster_seq)
            pickle.dump(name_cls_seq_embed, open(fname1, 'wb'))
            pickle.dump(self.new_sub_list, open(fname10, 'wb'))

        else:
            print('load cluster Bert embeddings')
            name_cls_seq_embed = pickle.load(open(fname1, 'rb'))
            print('load new triple List')
            self.new_trp_List = pickle.load(open(fname2, 'rb'))
            print('load name cluster seq')
            self.name_cluster_seq = pickle.load(open(fname3, 'rb'))
            print('load name cluster result')
            self.cluster_res = pickle.load(open(fname4, 'rb'))

            self.cluster_res_sub = pickle.load(open(fname12, 'rb'))
            print('load ambi name2triple id')
            self.ambi_name2triple_id = pickle.load(open(fname5, 'rb'))
            print('load new sub_list')
            self.new_sub_list = pickle.load(open(fname10, 'rb'))
            print()

        self.cluster_first_stage_res = [0 for i in range(len(self.side_info.trpIds))]
        for i, trp_id in enumerate(self.cluster_res):
            for id in trp_id:
                self.cluster_first_stage_res[id] = i
        cluster_test_triple(self.p, self.side_info, self.cluster_first_stage_res, self.true_ent2clust,
                            self.true_clust2ent,
                            print_or_not=True)

        cluster_bert_embedding = numpy.array(
            [sub_v for v in name_cls_seq_embed.values() for sub_v in v.values()]).squeeze(1)
        print('----------------------------------------')

        fname1 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/cls_link_res' + str(
            self.threshold)
        fname2 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/tri_link_res' + str(
            self.threshold)
        fname3 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/ctxt_link_res' + str(
            self.threshold)
        fname4 = '../file/' + self.p.dataset + '_' + self.p.split + '/' + folder2 + '/self.tri_link_res_kl' + str(
            self.threshold)

        if not checkFile(fname3):
            cls_link_res = get_sims_dict(name_cls_seq_embed, desc_embed_dict)
            self.tri_link_res = get_sims_dict(bert_tri_embedding, desc_embed_dict)
            self.ctxt_link_res = get_sims_dict(bert_tri_ctxt_embed_dict, desc_embed_dict)
            pickle.dump(cls_link_res, open(fname1, 'wb'))
            pickle.dump(self.tri_link_res, open(fname2, 'wb'))
            pickle.dump(self.ctxt_link_res, open(fname3, 'wb'))
        else:
            cls_link_res = pickle.load(open(fname1, 'rb'))
            self.tri_link_res = pickle.load(open(fname2, 'rb'))
            self.ctxt_link_res = pickle.load(open(fname3, 'rb'))

        num = sum(len(i) for i in self.cluster_res_sub)
        tri_cand_ent_num, most_occ_half_num, cls_len_num, only_one_cand_num, cls_num = 0, 0, 0, 0, 0
        high_conf_cls = dict()
        for k, v in cls_link_res.items():
            high_conf_cls[k] = v
        high_conf_trient, high_conf_npent = [], set()
        high_conf_np = set()

        cls_link_conf = {}
        for k, v in cls_link_res.items():
            if len(v) > 1:
                cls_link_conf[k] = sigmoid((v[0][1] - v[1][1]) / v[0][1])
            else:
                cls_link_conf[k] = 0.5
        sorted_items = sorted(
            [(k, v, idx) for idx, (k, v) in enumerate(cls_link_conf.items())],
            key=lambda x: x[1],
            reverse=True
        )

        num = 0
        filter_sorted_items = []
        for t in sorted_items:
            v = cls_link_res[t[0]]
            cls_link_ent = v[0][0]
            cls_trps = self.cluster_res_sub[t[2]]
            if len(v) > 1:
                if len(cls_trps) >= 3:
                    num += 1
                    if get_vote_result_wrong(self.ctxt_link_res, cls_trps) == cls_link_ent:
                        filter_sorted_items.append(t)

        final_sorted_items = filter_sorted_items[0:int(len(filter_sorted_items) * rate)]
        for t in final_sorted_items:
            v = cls_link_res[t[0]]
            if len(v) == 0:
                print()
            cls_link_ent = v[0][0]
            cls_trps = self.cluster_res_sub[t[2]]
            tri_link_ent = [self.ctxt_link_res[cls_trp_id][0][0] for cls_trp_id in cls_trps]
            if len(cls_trps) >= 3:
                ent_cnt = Counter(tri_link_ent)
                if len(list(ent_cnt.keys())) > 3:
                    tri_cand_ent_num += 1
                ratio = list(ent_cnt.values())[0] / len(tri_link_ent)
                if ratio > 0.5:
                    most_occ_half_num += 1
                if len(v) > 1:
                    tri_link_ent_ = [self.ctxt_link_res[cls_trp_id] for cls_trp_id in cls_trps]
                    for tri_link in tri_link_ent_:
                        if len(v) != len(tri_link):
                            print('..........................................................')
                    if get_vote_result(self.ctxt_link_res, cls_link_ent, cls_trps) >= 0.5:
                        for i in cls_trps:
                            id = self.side_info.trpIds[i]
                            if self.ctxt_link_res[i][0][0] == cls_link_ent:
                                high_conf_trient.append((cls_link_ent, i))
                                high_conf_np.add(self.side_info.id2sub[id[0]])
                                high_conf_npent.add((t[0], cls_link_ent, i))
                    else:
                        del high_conf_cls[t[0]]
                else:
                    only_one_cand_num += 1
                    tri_link_ent = [self.ctxt_link_res[cls_trp_id][0][0] for cls_trp_id in cls_trps]
                    ent_cnt = Counter(tri_link_ent)
                    for i in cls_trps:
                        id = self.side_info.trpIds[i]
                        high_conf_trient.append((cls_link_ent, i))
                        high_conf_np.add(self.side_info.id2sub[id[0]])
                        high_conf_npent.add((t[0], cls_link_ent, i))
            else:
                cls_len_num += 1
                del high_conf_cls[t[0]]


        tri_cand_ent_num /= len(self.cluster_res)
        most_occ_half_num /= len(self.cluster_res)
        cls_len_num /= len(self.cluster_res)
        only_one_cand_num /= len(self.cluster_res)

        print('candidate ent num > 3 ratio:', tri_cand_ent_num)
        print('most occurrence link ent ratio > 0.5:', most_occ_half_num)
        print('cls occ len < 3:', cls_len_num)
        print('only one cand:', only_one_cand_num)

        true_link_ratio = 0
        for trient in high_conf_trient:
            wiki_link = self.side_info.triples[trient[1]]['subject_wiki_link']
            if wiki_link == trient[0]:
                true_link_ratio += 1
        true_link_ratio /= len(high_conf_trient)
        true_link_ratio_uni = 0
        for tri, ent in self.ctxt_link_res.items():
            wiki_link = self.side_info.triples[tri]['subject_wiki_link']
            if wiki_link == ent[0][0]:
                true_link_ratio_uni += 1

        true_link_ratio_uni /= len(self.ctxt_link_res)
        print('tri link res acc:', true_link_ratio_uni)
        print('high conf cluster num:', len(final_sorted_items))
        print('high conf triple num:', len(high_conf_trient))
        print('high conf np num: ', len(high_conf_np))
        print('clusters num: ', len(self.cluster_res))
        print('high conf link res acc: ', true_link_ratio)
        print()

        self.high_tri_id = [tp[1] for tp in high_conf_trient]
        self.seed_list_cano, self.seed_list_link = [], []
        for ent_tri in high_conf_trient:
            np_id = self.side_info.trpIds[ent_tri[1]][0]
            np = self.side_info.sub_list[np_id]
            seed_pair = (np, ent_tri[0], ent_tri[1])
            self.seed_list_link.append(seed_pair)

        self.seed_list_cano = group_by_ent(list(high_conf_npent))
        print()

    def enhance(self):
        tri_same_cls_id = dict()
        for i, cls_id in enumerate(self.cluster_first_stage_res):
            same_cls_id = self.cluster_res[cls_id].copy()
            if i in same_cls_id:
                same_cls_id.remove(i)
            tri_same_cls_id[i] = same_cls_id
        self.bert_model.fine_tune(self.seed_list_cano, self.seed_list_link, self.side_info.triple_List,
                                  self.ent_link_desc, tri_same_cls_id, self.ctxt_link_res, self.iter, self.high_tri_id)

    def fit(self, rate=0.1):
        print(">>> [Stage 1] 开始第一阶段微调训练")
        self.bert_model = Bert_Model(self.p, self.side_info)

        last_tri_assignments = None
        last_ari = 0.0
        max_epochs = 10

        for i in range(max_epochs):
            self.iter = i
            print(f'\n--- 训练 Epoch {i} ---')

            self.get_seed(rate)

            current_tri_assignments = self.get_tri_assignments(self.cluster_res_sub)

            if last_tri_assignments is not None and i>0:
                current_ari = adjusted_rand_score(last_tri_assignments, current_tri_assignments)
                change_rate = abs(current_ari - last_ari) / (last_ari + 1e-9)
                print(f"[收敛判定] 当前与上轮ARI: {current_ari:.4f}, 变化率: {change_rate:.2%}")

                if change_rate <= 0.01:
                    print(f"!!! 阶段一收敛 (变化率 < 1%)，停止于 iter = {i}")
                    break
                last_ari = current_ari

            last_tri_assignments = current_tri_assignments
            self.enhance()

        self.test_sec()
