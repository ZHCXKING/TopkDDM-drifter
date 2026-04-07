import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# %%
class BPRModel(nn.Module):
    def __init__(self, num_users, num_items, dim):
        super().__init__()
        self.user_embed = nn.Embedding(num_users, dim)
        self.item_embed = nn.Embedding(num_items, dim)
        nn.init.normal_(self.user_embed.weight, std=0.01)
        nn.init.normal_(self.item_embed.weight, std=0.01)
    def forward(self, u, i):
        user_e = self.user_embed(u)
        item_e = self.item_embed(i)
        return (user_e * item_e).sum(dim=-1)
    def get_row_embeddings(self, u, i):
        return self.user_embed(u), self.item_embed(i)
# %%
class NCFModel(nn.Module):
    def __init__(self, num_users, num_items, dim):
        super().__init__()
        self.embed_user_GMF = nn.Embedding(num_users, dim)
        self.embed_item_GMF = nn.Embedding(num_items, dim)
        self.embed_user_MLP = nn.Embedding(num_users, dim)
        self.embed_item_MLP = nn.Embedding(num_items, dim)
        self.mlp_layers = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, dim // 4),
            nn.ReLU()
        )
        self.prediction_layer = nn.Linear(dim + (dim // 4), 1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, u, i):
        user_gmf = self.embed_user_GMF(u)
        item_gmf = self.embed_item_GMF(i)
        mf_vector = user_gmf * item_gmf
        user_mlp = self.embed_user_MLP(u)
        item_mlp = self.embed_item_MLP(i)
        mlp_vector = self.mlp_layers(torch.cat([user_mlp, item_mlp], dim=-1))
        combined = torch.cat([mf_vector, mlp_vector], dim=-1)
        prediction = self.prediction_layer(combined)
        return self.sigmoid(prediction).view(-1)
    def get_row_embeddings(self, u, i):
        u_emb = torch.cat([self.embed_user_GMF(u), self.embed_user_MLP(u)], dim=-1)
        i_emb = torch.cat([self.embed_item_GMF(i), self.embed_item_MLP(i)], dim=-1)
        return u_emb, i_emb
# %%
class BiVAEModel(nn.Module):
    def __init__(self, num_users, num_items, dim):
        super().__init__()
        self.user_mu = nn.Embedding(num_users, dim)
        self.user_logvar = nn.Embedding(num_users, dim)
        self.item_mu = nn.Embedding(num_items, dim)
        self.item_logvar = nn.Embedding(num_items, dim)
    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu
    def forward(self, u, i):
        u_m, u_v = self.user_mu(u), self.user_logvar(u)
        i_m, i_v = self.item_mu(i), self.item_logvar(i)
        z_u = self.reparameterize(u_m, u_v)
        z_i = self.reparameterize(i_m, i_v)
        prob = (z_u * z_i).sum(dim=-1)
        return prob, u_m, u_v, i_m, i_v
    def get_row_embeddings(self, u, i):
        return self.user_mu(u), self.item_mu(i)
# %%
class RecManager:
    def __init__(self, model_type, num_users, num_items, dim=64, epochs=1, batch_size=512):
        self.model_type = model_type
        self.num_users = num_users
        self.num_items = num_items
        self.dim = dim
        self.default_epochs = epochs
        self.default_batch_size = batch_size
        if model_type == "BPR":
            self.model = BPRModel(num_users, num_items, dim).to(device)
        elif model_type == "NCF":
            self.model = NCFModel(num_users, num_items, dim).to(device)
        elif model_type == "BiVAE":
            self.model = BiVAEModel(num_users, num_items, dim).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
    def train_on_df(self, df, epochs=None, batch_size=None):
        epochs = epochs if epochs is not None else self.default_epochs
        batch_size = batch_size if batch_size is not None else self.default_batch_size
        self.model.train()
        user_ids = df['user_id'].values
        item_ids = df['item_id'].values
        n_samples = len(user_ids)
        for epoch in range(epochs):
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            epoch_loss = 0
            for start_idx in range(0, n_samples, batch_size):
                batch_idx = indices[start_idx: start_idx + batch_size]
                u = torch.LongTensor(user_ids[batch_idx]).to(device)
                i = torch.LongTensor(item_ids[batch_idx]).to(device)
                neg_i = torch.randint(0, self.num_items, (len(u),)).to(device)
                self.optimizer.zero_grad()
                loss = 0
                if self.model_type == "BPR":
                    pos_scores = self.model(u, i)
                    neg_scores = self.model(u, neg_i)
                    loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
                elif self.model_type == "NCF":
                    pos_scores = self.model(u, i)
                    neg_scores = self.model(u, neg_i)
                    loss = F.binary_cross_entropy(pos_scores, torch.ones_like(pos_scores)) + \
                           F.binary_cross_entropy(neg_scores, torch.zeros_like(neg_scores))
                elif self.model_type == "BiVAE":
                    recon, u_m, u_v, i_m, i_v = self.model(u, i)
                    neg_recon, _, _, _, _ = self.model(u, neg_i)
                    loss_recon = F.binary_cross_entropy_with_logits(recon, torch.ones_like(recon)) + \
                                 F.binary_cross_entropy_with_logits(neg_recon, torch.zeros_like(neg_recon))
                    kl_u = -0.5 * torch.sum(1 + u_v - u_m.pow(2) - u_v.exp())
                    kl_i = -0.5 * torch.sum(1 + i_v - i_m.pow(2) - i_v.exp())
                    loss = loss_recon + 0.01 * (kl_u + kl_i) / len(u)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()
    def get_embeddings(self, df_row):
        self.model.eval()
        with torch.no_grad():
            u_id = torch.LongTensor([int(df_row['user_id'])]).to(device)
            i_id = torch.LongTensor([int(df_row['item_id'])]).to(device)
            u_emb, i_emb = self.model.get_row_embeddings(u_id, i_id)
            x = u_emb.squeeze(0).cpu().numpy()
            y = i_emb.squeeze(0).cpu().numpy()
            return x, y
    def recommend_k(self, user_id, k=10):
        self.model.eval()
        with torch.no_grad():
            u = torch.LongTensor([user_id]).to(device)
            if self.model_type == "NCF":
                all_items = torch.arange(self.num_items).to(device)
                u_expand = u.expand(self.num_items)
                scores = self.model(u_expand, all_items)
            else:
                u_e, _ = self.model.get_row_embeddings(u, torch.LongTensor([0]).to(device))
                if self.model_type == "BiVAE":
                    all_i_e = self.model.item_mu.weight
                else:
                    all_i_e = self.model.item_embed.weight
                scores = torch.matmul(u_e, all_i_e.T).squeeze()
            _, indices = torch.topk(scores, k)
            return indices.cpu().numpy()
    def retrain(self, df, epochs=None, batch_size=None):
        self.train_on_df(df, epochs=epochs, batch_size=batch_size)