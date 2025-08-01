import torch
import torch.optim as optim
import torch.nn.functional as F


class EWC_CorrectedAnchor:
    def __init__(self, net, lr, lambda_ewc, name="", exclude_activation_params=False):
        self.exclude_activation_params = exclude_activation_params
        self.name = name
        self.lr = lr
        self.lambda_ewc = lambda_ewc
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = net.to(self.device)
        self.optimizer = optim.SGD(params=self.net.parameters(), lr=self.lr)
        self.optim_copy = self.optimizer

        self.penalty_centers = []

    def train(self, train_data_loader):
        self.net.train()
        correct = 0
        total_loss = 0
        total_samples = 0

        for data, target in train_data_loader:
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()
            output = self.net(data)
            loss = F.nll_loss(output, target)
            if self.penalty_centers:
                loss += self.lambda_ewc * self.penalty()
            loss.backward()
            self.optimizer.step()

            batch_size = data.size(0)
            total_loss += loss.item() * batch_size  # scale loss by batch size
            total_samples += batch_size

            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

        avg_loss = total_loss / total_samples
        train_acc = 100.0 * correct / total_samples
        return train_acc, avg_loss

    def validate(self, val_data_loader):
        self.net.eval()
        correct = 0
        total_loss = 0
        total_samples = 0

        with torch.no_grad():
            for data, target in val_data_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.net(data)
                loss = F.nll_loss(output, target)

                total_loss += loss.item() * data.size(0)
                total_samples += data.size(0)

                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

        avg_loss = total_loss / total_samples
        val_acc = 100.0 * correct / total_samples
        return val_acc, avg_loss

    def test(self, test_data_loader):
        self.net.eval()
        test_loss = 0
        correct = 0
        with torch.no_grad():
            for data, target in test_data_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.net(data)
                test_loss += F.nll_loss(output, target, reduction="sum").item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

        test_loss /= len(test_data_loader.dataset)
        test_acc = 100.0 * correct / len(test_data_loader.dataset)
        return test_loss, test_acc

    def test_all_tasks(self, all_task_data, results, task_idx):
        for i, (_, _, test_loader) in enumerate(all_task_data.values()):
            loss, acc = self.test(test_loader)
            results.iat[task_idx, i] = acc

    def reset_optimizer(self):
        self.optimizer = self.optim_copy

    def is_excluded_param(self, name):
        if self.exclude_activation_params:
            return "activation" in name
        else:
            return False

    def compute_fisher_and_store(self, dataloader):
        fisher = {
            n: torch.zeros_like(p)
            for n, p in self.net.named_parameters()
            if p.requires_grad and not self.is_excluded_param(n)
        }

        self.net.eval()

        for data, target in dataloader:
            self.optimizer.zero_grad()
            data, target = data.to(self.device), target.to(self.device)
            output = self.net(data)
            loss = F.cross_entropy(output, target)
            loss.backward()

            for n, p in self.net.named_parameters():
                if p.grad is not None and not self.is_excluded_param(n):
                    fisher[n] += p.grad.data.pow(2)

        for n in fisher:
            fisher[n] /= len(dataloader)

        current_params = {
            n: p.clone().detach()
            for n, p in self.net.named_parameters()
            if p.requires_grad and not self.is_excluded_param(n)
        }

        theta_tilde = self._compute_tilde_theta(current_params, fisher)

        self.penalty_centers.append({"fisher": fisher, "theta_tilde": theta_tilde})

    def _compute_tilde_theta(self, theta_star, fisher_current):
        # If this is the first task, tilde_theta = theta_star
        if not self.penalty_centers:
            return theta_star

        # Sum of all past fishers + current
        F_total = {n: fisher_current[n].clone() for n in fisher_current}
        for penalty in self.penalty_centers:
            for n in F_total:
                F_total[n] += penalty["fisher"][n]

        # Compute RHS of the formula
        rhs = {}
        for n in F_total:
            rhs[n] = F_total[n] * theta_star[n]
            for penalty in self.penalty_centers:
                rhs[n] -= penalty["fisher"][n] * penalty["theta_tilde"][n]

        # Invert current Fisher (elementwise since diagonal)
        theta_tilde = {
            n: rhs[n] / (fisher_current[n] + 1e-8)  # add epsilon to avoid div-by-zero
            for n in rhs
        }

        return theta_tilde

    def penalty(self):
        loss = 0
        for penalty in self.penalty_centers:
            fisher = penalty["fisher"]
            theta_tilde = penalty["theta_tilde"]
            for n, p in self.net.named_parameters():
                if p.requires_grad and not self.is_excluded_param(n):
                    _loss = fisher[n] * (p - theta_tilde[n]).pow(2)
                    loss += _loss.sum()

        return loss
