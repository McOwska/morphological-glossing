"""Learned morpheme embeddings -> BiLSTM -> linear-chain CRF."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class LinearChainCRF(nn.Module):
    def __init__(self, num_labels):
        super().__init__()
        self.start = nn.Parameter(torch.zeros(num_labels))
        self.end = nn.Parameter(torch.zeros(num_labels))
        self.transitions = nn.Parameter(torch.zeros(num_labels, num_labels))  # previous, next

    def log_partition(self, emissions, mask):
        scores = self.start + emissions[:, 0]
        for t in range(1, emissions.size(1)):
            next_scores = torch.logsumexp(scores.unsqueeze(2) + self.transitions, dim=1) + emissions[:, t]
            scores = torch.where(mask[:, t, None], next_scores, scores)
        return torch.logsumexp(scores + self.end, dim=1)

    def neg_log_likelihood(self, emissions, tags, mask):
        score = self.start[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, emissions.size(1)):
            step = self.transitions[tags[:, t - 1], tags[:, t]] + emissions[:, t].gather(1, tags[:, t, None]).squeeze(1)
            score = score + step * mask[:, t]
        last_tags = tags.gather(1, (mask.sum(1) - 1)[:, None]).squeeze(1)
        score = score + self.end[last_tags]
        return (self.log_partition(emissions, mask) - score).mean()

    @torch.no_grad()
    def marginals(self, emissions, mask):
        """Token posterior probabilities from log-space forward/backward; padding is zero."""
        forward = [self.start + emissions[:, 0]]
        for t in range(1, emissions.size(1)):
            step = torch.logsumexp(forward[-1].unsqueeze(2) + self.transitions, dim=1) + emissions[:, t]
            forward.append(torch.where(mask[:, t, None], step, forward[-1]))
        backward = self.end.expand_as(forward[0])
        log_z = torch.logsumexp(forward[-1] + self.end, dim=1)
        posteriors = []
        for t in range(emissions.size(1) - 1, -1, -1):
            posteriors.append((forward[t] + backward - log_z[:, None]).exp())
            if t:
                step = torch.logsumexp(self.transitions + (emissions[:, t] + backward).unsqueeze(1), dim=2)
                backward = torch.where(mask[:, t, None], step, backward)
        return torch.stack(posteriors[::-1], dim=1).masked_fill(~mask[:, :, None], 0)

    @torch.no_grad()
    def decode(self, emissions, mask):
        scores = self.start + emissions[:, 0]
        backpointers = []
        for t in range(1, emissions.size(1)):
            best, previous = (scores.unsqueeze(2) + self.transitions).max(dim=1)
            scores = torch.where(mask[:, t, None], best + emissions[:, t], scores)
            backpointers.append(previous)
        last = (scores + self.end).argmax(1)
        paths = []
        for b, length in enumerate(mask.sum(1).tolist()):
            path = [last[b].item()]
            for t in range(length - 2, -1, -1):
                path.append(backpointers[t][b, path[-1]].item())
            paths.append(list(reversed(path)))
        return paths


class GlossTagger(nn.Module):
    def __init__(self, num_morphemes, num_labels, embedding_dim=64, hidden_size=128):
        super().__init__()
        self.embedding = nn.Embedding(num_morphemes, embedding_dim, padding_idx=0)
        self.encoder = nn.LSTM(embedding_dim, hidden_size, batch_first=True, bidirectional=True)
        self.projection = nn.Linear(2 * hidden_size, num_labels)
        self.crf = LinearChainCRF(num_labels)

    def forward(self, morphemes, mask):
        packed = pack_padded_sequence(self.embedding(morphemes), mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=morphemes.size(1))
        return self.projection(encoded)

    @torch.no_grad()
    def predict(self, morphemes, mask):
        return self.crf.decode(self(morphemes, mask), mask)
