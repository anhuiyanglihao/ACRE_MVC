import torch

from MultiViewGenerator import MultiViewGenerator
from network import Network
from metric import valid
import argparse
from dataloader import load_data

# MNIST-USPS
# BDGP
# Hdigit
# Caltech-2V
# Caltech-3V
# Caltech-4V
# Caltech-5V


Dataname = 'Hdigit'
parser = argparse.ArgumentParser(description='test')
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
parser.add_argument("--temperature_kl", default=1)
parser.add_argument("--temperature_a", default=1)
parser.add_argument("--lambda_dist", default=1)
parser.add_argument("--lambda_gen_cl", default=1)
parser.add_argument("--lambda_con", default=1)
parser.add_argument("--lambda_kl", default=1)


args = parser.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset, dims, view, data_size, class_num = load_data(args.dataset)
model = Network(view, dims, args.feature_dim, args.high_feature_dim, class_num, device, beta=args.temperature_a)
generator = MultiViewGenerator(args.high_feature_dim, num_views=view + 1)
model = model.to(device)
generator = generator.to(device)
checkpoint = torch.load('./models/' + args.dataset + '.pth')
model.load_state_dict(checkpoint)
print("Dataset:{}".format(args.dataset))
print("Datasize:" + str(data_size))
print("Loading models...")
acc, nmi, pur = valid(model, device, dataset, view, data_size, class_num, eval_h=True)
print("ACC = {:.4f} NMI = {:.4f} PUR = {:.4f}".format(acc, nmi, pur))