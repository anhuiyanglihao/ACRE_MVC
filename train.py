import sys
import time

import torch
import torch.nn.functional as F

from Fusion import FusionModule
from MultiViewGenerator import MultiViewGenerator
from network import Network
from metric import valid
from torch.utils.data import Dataset
import numpy as np
import argparse
import random
from loss import Loss, target_distribution
from dataloader import load_data
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment

# MNIST-USPS
# BDGP
# Hdigit
# synthetic3d
# Caltech-2V
# Caltech-3V
# Caltech-4V
# Caltech-5V
Dataname = 'Caltech-5V'
parser = argparse.ArgumentParser(description='train')
parser.add_argument('--dataset', default=Dataname)
parser.add_argument('--batch_size', default=256, type=int)
parser.add_argument("--temperature_f", default=0.5)
parser.add_argument("--temperature_l", default=1.0)
parser.add_argument("--learning_rate", default=0.0003)
parser.add_argument("--gen_learning_rate", default=0.0003)
parser.add_argument("--q_fusion_learning_rate", default=1)
parser.add_argument("--weight_decay", default=0.)
parser.add_argument("--workers", default=8)
parser.add_argument("--mse_epochs", default=200)
parser.add_argument("--con_epochs", default=50)
parser.add_argument("--feature_dim", default=512)
parser.add_argument("--high_feature_dim", default=128)
args = parser.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if args.dataset == "MNIST-USPS":
    args.con_epochs = 50
    seed = 10
    args.temperature_kl = 0.7
    args.temperature_a = 0.7
    args.lambda_dist = 0.1
    args.lambda_gen_cl = 100

    args.lambda_con = 1000
    args.lambda_kl = 1000
if args.dataset == "Hdigit":
    args.con_epochs = 50
    args.temperature_kl=0.3
    args.temperature_a= 0.5
    seed = 10

    args.lambda_dist=0.01
    args.lambda_gen_cl = 0.001
    args.lambda_con = 10
    args.lambda_kl = 100

if args.dataset == "BDGP":
    args.con_epochs = 10
    seed = 10
    # 温度系数
    args.temperature_a = 0.5
    args.temperature_kl = 0.4
    # 超参数
    args.lambda_dist = 0.6
    args.lambda_con = 1
    args.lambda_kl = 0.001
    args.lambda_gen_cl = 1

if args.dataset == "synthetic3d":
    args.con_epochs = 100
    seed = 10
    args.temperature_a = 1
    args.temperature_kl= 0.5

    args.lambda_con = 1
    args.lambda_kl = 1
    args.lambda_gen_cl = 1
    args.lambda_dist = 0.7

if args.dataset == "Caltech-2V":
    seed = 10
    args.con_epochs = 100
    args.temperature_a= 0.5
    args.temperature_kl= 1
    args.lambda_con = 0.1
    args.lambda_kl = 0.001
    args.lambda_dist=0.8
    args.lambda_gen_cl = 1

if args.dataset == "Caltech-3V":
    seed = 10
    args.con_epochs = 150
    args.temperature_a = 0.8
    args.temperature_kl =0.1
    args.lambda_con = 10
    args.lambda_kl = 0.1
    args.lambda_gen_cl = 1
    args.lambda_dist=0.7

if args.dataset == "Caltech-4V":
    args.con_epochs = 150
    args.temperature_a= 0.6
    args.temperature_kl=0.7
    seed = 10
    args.lambda_con = 100
    args.lambda_kl = 100
    args.lambda_gen_cl = 1
    args.lambda_dist = 0.7

if args.dataset == "Caltech-5V":
    args.con_epochs = 200
    args.temperature_a = 0.3
    args.temperature_kl = 0.2
    seed = 9
    args.lambda_con = 10
    args.lambda_kl = 0.001

    args.lambda_gen_cl = 1
    args.lambda_dist= 0.1

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # np.random.seed(seed)
    # random.seed(seed)
    torch.backends.cudnn.deterministic = True

start_time = time.time()
dataset, dims, view, data_size, class_num = load_data(args.dataset)

data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )

EPS = sys.float_info.epsilon


def pretrain(epoch):
    tot_loss = 0.
    criterion = torch.nn.MSELoss()
    for batch_idx, (xs, _, _) in enumerate(data_loader):
        for v in range(view):
            xs[v] = xs[v].to(device)
        optimizer.zero_grad()
        _, _, xrs, zs = model(xs)
        loss_list = []
        zfusion, xrs_fusion, _, _ = model.forward_fusion(zs, xrs, xs)
        for v in range(view):
            loss_list.append(criterion(xs[v], xrs[v]))
            loss_list.append(criterion(xs[v], xrs_fusion[v]))
        loss = sum(loss_list)
        loss.backward()
        optimizer.step()
        tot_loss += loss.item()
    print('Epoch {}'.format(epoch), 'Loss:{:.6f}'.format(tot_loss / len(data_loader)))


def contrastive_train(epoch):
    tot_loss_encoder = 0. # 总编码器损失
    tot_loss_generator = 0 # 总生成器损失
    mes = torch.nn.MSELoss()
    adversarial_negative_samples = [None] * (view + 1)
    adversarial_negative_samples_gen = [None] * (view + 1)
    for batch_idx, (xs, _, _) in enumerate(data_loader):
        for v in range(view):
            xs[v] = xs[v].to(device)
        optimizer.zero_grad()
        hs, qs, xrs, zs = model(xs)

        z_recon, xrs_recon, h_recon, q_recon = model.forward_fusion(zs, xrs, xs)
        hs.append(h_recon)
        qs.append(q_recon)

        with torch.no_grad():
            for v in range(view+1):
                adversarial_negative_samples[v] = generator(hs[v], view_idx=v)

        total_reconstruction_loss = 0
        loss_list_encoder = []
        for v in range(view):
            total_reconstruction_loss = total_reconstruction_loss+mes(xs[v], xrs[v])+ mes(xs[v], xrs_recon[v])

        loss_list_encoder.append(total_reconstruction_loss)


        for v in range(view+1):
            for w in range(v+1, view+1):
                loss_list_encoder.append(
                    criterion.Adversarial_Contrastive_Loss(hs[v], hs[w], adversarial_negative_samples[v])*args.lambda_con)
                loss_list_encoder.append(criterion.forward_label(qs[v], qs[w])*args.lambda_con)

        fusion_q, weights = fusion_module(qs)
        P_t = target_distribution(fusion_q, args.temperature_kl)  # [N, C]

        log_P_t = torch.log(P_t)
        kl_loss = 0.0
        for v in range(view + 1):
            qs[v] = torch.where( qs[v] < EPS, torch.tensor([EPS], device=P_t.device), P_t)
            kl_v = F.kl_div(log_P_t, qs[v], reduction='batchmean')
            kl_loss += kl_v

        loss_list_encoder.append(args.lambda_kl * kl_loss)
        loss_encoder = sum(loss_list_encoder)
        loss_encoder.backward()
        optimizer.step()
        tot_loss_encoder += loss_encoder.item()

        genOptimizer.zero_grad()
        hs, qs, xrs, zs= model(xs)
        z_recon, xrs_recon, h_recon, q_recon= model.forward_fusion(zs, xrs, xs)
        hs.append(h_recon)
        for v in range(view + 1):
            adversarial_negative_samples_gen[v] = generator(hs[v], view_idx=v)
        loss_contrastive_gen = 0

        for v in range(view+1):
            for w in range(v+1, view+1):
                loss_contrastive_gen += criterion.Adversarial_Contrastive_Loss(hs[v], hs[w],
                                                                               adversarial_negative_samples_gen[v])
        loss_contrastive_gen_final = -loss_contrastive_gen* args.lambda_gen_cl
        total_distance_loss = 0
        for v in range(view+1):
            total_distance_loss += mes(adversarial_negative_samples_gen[v], hs[v])
        loss_generator = loss_contrastive_gen_final + args.lambda_dist * total_distance_loss
        loss_generator.backward()
        genOptimizer.step()
        tot_loss_generator += loss_generator.item()
    print('Epoch {}'.format(epoch), 'Encoder Loss:{:.6f}'.format(tot_loss_encoder / len(data_loader)),
          'Generator Loss:{:.6f}'.format(tot_loss_generator / len(data_loader)))

accs = []
nmis = []
purs = []
T = 1
for T in [1]:
       setup_seed(seed)
       model = Network(view, dims, args.feature_dim, args.high_feature_dim, class_num, device, beta=args.temperature_a)
       generator = MultiViewGenerator(args.high_feature_dim, num_views=view + 1)
       generator.to(device)
       model = model.to(device)
       fusion_module = FusionModule(view + 1)

       criterion = Loss(args.batch_size, class_num, args.temperature_f, args.temperature_l, device).to(device)
       optimizer = torch.optim.Adam(
           [
               {'params': model.parameters(), 'lr': args.learning_rate},
               {'params': fusion_module.parameters(), 'lr': args.q_fusion_learning_rate}
           ]

           , lr=args.learning_rate, weight_decay=args.weight_decay)
       genOptimizer = torch.optim.Adam(generator.parameters(), lr=args.gen_learning_rate,
                                       weight_decay=args.weight_decay)
       best_acc, best_nmi, best_pur = 0, 0, 0

       epoch = 1
       while epoch <= args.mse_epochs:
           pretrain(epoch)
           epoch += 1
       while epoch <= args.mse_epochs + args.con_epochs:
           contrastive_train(epoch)
           acc, nmi, pur = valid(model, device, dataset, view, data_size, class_num, eval_h=False)
           if acc > best_acc:
               best_acc, best_nmi, best_pur = acc, nmi, pur
               print('Epoch {}'.format(epoch), 'ACC:{:.4f}'.format(acc), 'NMI:{:.4f}'.format(nmi),
                     'PUR:{:.4f}'.format(pur))
               state = model.state_dict()
               torch.save(state, './models/' + args.dataset + '.pth')
           epoch += 1

       print("Total time={}".format((time.time() - start_time)))