from local_code.base_class.method import method
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
import os
import numpy as np

class GCN_Layer(nn.Module):
    def __init__(self, in_f, out_f):#initialize GCN layer with input and output dimensions
        super(GCN_Layer, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_f, out_f))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adj):#forward pass of GCN layer
        support = torch.mm(x, self.weight)
        output = torch.spmm(adj, support)
        return output

class GCN_Net(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout):
        super(GCN_Net, self).__init__()
        self.gc1 = GCN_Layer(nfeat, nhid)#first GCN layer
        self.gc2 = GCN_Layer(nhid, nclass)#second GCN layer
        self.dropout = dropout#dropout rate

    def forward(self, x, adj):#forward pass
        x = F.relu(self.gc1(x, adj))#ReLU activation after first GCN layer
        x = F.dropout(x, self.dropout, training=self.training)#dropout for regularization
        x = self.gc2(x, adj)#second GCN layer without activation
        return F.log_softmax(x, dim=1)#log softmax for output probabilities

class Method_GCN(method):
    data = None
    max_epoch = 200#parameters for training
    learning_rate = 0.01
    weight_decay = 5e-4
    hidden_dim = 16
    dropout = 0.5
    random_seed = 2

    def run(self):
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
        torch.manual_seed(self.random_seed)

        # Load data
        features = self.data['graph']['X']
        adj = self.data['graph']['utility']['A']
        labels = self.data['graph']['y']
        idx_train = self.data['train_test_val']['idx_train']
        idx_test = self.data['train_test_val']['idx_test']

        model = GCN_Net(
            nfeat=features.shape[1], 
            nhid=self.hidden_dim, 
            nclass=labels.max().item() + 1, 
            dropout=self.dropout
        )
        optimizer = optim.Adam(model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

        #empty lists to store loss and accuracy history for plotting
        loss_history = []
        acc_history = []
        
        print(f"Training GCN model...")
        
        # Training loop
        for epoch in range(self.max_epoch):
            model.train()
            optimizer.zero_grad()
            output = model(features, adj)
            
            # calculate loss using negative log likelihood loss function
            loss_train = F.nll_loss(output[idx_train], labels[idx_train])
            loss_train.backward()
            optimizer.step()
            
            # calculate accuracy on training set
            model.eval()
            output = model(features, adj)
            prev_out = output[idx_train].max(1)[1]
            acc_train = prev_out.eq(labels[idx_train]).sum().item() / len(idx_train)
            
            loss_history.append(loss_train.item())
            acc_history.append(acc_train)
            
            if epoch % 50 == 0:
                print(f'Epoch: {epoch:03d}, Loss: {loss_train.item():.4f}, Acc: {acc_train:.4f}')

        # plot loss and accuracy curves
        node_count = features.shape[0]
        self.plot_results(loss_history, acc_history, node_count)

        model.eval()
        output = model(features, adj)
        return {'y_pred': output[idx_test].max(1)[1], 'y_true': labels[idx_test]}

    def plot_results(self, loss_hist, acc_hist, node_count):
        folder_path = './result/stage_5_result'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # Loss Curve
        plt.figure(figsize=(8, 5))
        plt.plot(loss_hist, color='red', label='Training Loss')
        plt.title(f'Loss Curve (Nodes: {node_count})')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(f"{folder_path}/loss_{node_count}.png")
        plt.close()

        # Accuracy Curve
        plt.figure(figsize=(8, 5))
        plt.plot(acc_hist, color='green', label='Training Accuracy')
        plt.title(f'Accuracy Curve (Nodes: {node_count})')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
        plt.savefig(f"{folder_path}/accuracy_{node_count}.png")
        plt.close()
        
        print(f"Saved Loss and Accuracy plots to {folder_path}")
