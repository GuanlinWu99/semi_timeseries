# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMClassifier(nn.Module):
    """
    LSTM-based classifier for time series data

    Args:
        input_size: number of features in input (e.g., 35 for ALFA)
        hidden_size: hidden size of LSTM
        num_layers: number of LSTM layers
        num_classes: number of output classes
        bidirectional: whether to use bidirectional LSTM
        dropout: dropout rate
    """
    def __init__(self,
                 input_size=35,
                 hidden_size=128,
                 num_layers=2,
                 num_classes=10,
                 bidirectional=False,
                 dropout=0.3,
                 **kwargs):
        super(LSTMClassifier, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Feature dimension after LSTM
        self.num_features = hidden_size * self.num_directions

        # Classification head
        self.fc = nn.Linear(self.num_features, num_classes)

    def extract(self, x):
        """
        Extract features from input

        Args:
            x: input tensor of shape (batch_size, seq_len, input_size)

        Returns:
            features: tensor of shape (batch_size, hidden_size * num_directions)
        """
        # x shape: (batch_size, seq_len, input_size)
        batch_size = x.size(0)

        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x)
        # lstm_out shape: (batch_size, seq_len, hidden_size * num_directions)
        # h_n shape: (num_layers * num_directions, batch_size, hidden_size)

        if self.bidirectional:
            # Concatenate last hidden states from both directions
            # h_n[-2]: last layer forward, h_n[-1]: last layer backward
            features = torch.cat((h_n[-2], h_n[-1]), dim=1)
        else:
            # Take the last hidden state
            features = h_n[-1]

        # features shape: (batch_size, hidden_size * num_directions)
        features = self.dropout(features)

        return features

    def forward(self, x, only_fc=False, only_feat=False, **kwargs):
        """
        Forward pass

        Args:
            x: input tensor or features
            only_fc: if True, x is features and only apply fc layer
            only_feat: if True, only return features without fc layer

        Returns:
            logits or features or both
        """
        if only_fc:
            logits = self.fc(x)
            return logits

        features = self.extract(x)

        if only_feat:
            return features

        logits = self.fc(features)

        result_dict = {'logits': logits, 'feat': features}
        return result_dict


class TransformerClassifier(nn.Module):
    """
    Transformer-based classifier for time series data

    Args:
        input_size: number of features in input (e.g., 35 for ALFA)
        d_model: dimension of transformer model
        nhead: number of attention heads
        num_layers: number of transformer layers
        num_classes: number of output classes
        dim_feedforward: dimension of feedforward network
        dropout: dropout rate
    """
    def __init__(self,
                 input_size=35,
                 d_model=128,
                 nhead=4,
                 num_layers=2,
                 num_classes=10,
                 dim_feedforward=256,
                 dropout=0.3,
                 **kwargs):
        super(TransformerClassifier, self).__init__()

        self.input_size = input_size
        self.d_model = d_model
        self.num_classes = num_classes

        # Input projection
        self.input_proj = nn.Linear(input_size, d_model)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout)

        # Transformer encoder
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Feature dimension
        self.num_features = d_model

        # Classification head
        self.fc = nn.Linear(d_model, num_classes)

    def extract(self, x):
        """
        Extract features from input

        Args:
            x: input tensor of shape (batch_size, seq_len, input_size)

        Returns:
            features: tensor of shape (batch_size, d_model)
        """
        # Project input to d_model dimension
        x = self.input_proj(x)  # (batch_size, seq_len, d_model)

        # Add positional encoding
        x = self.pos_encoder(x)

        # Transformer encoding
        x = self.transformer_encoder(x)  # (batch_size, seq_len, d_model)

        # Global average pooling over sequence dimension
        features = torch.mean(x, dim=1)  # (batch_size, d_model)

        features = self.dropout(features)

        return features

    def forward(self, x, only_fc=False, only_feat=False, **kwargs):
        """
        Forward pass

        Args:
            x: input tensor or features
            only_fc: if True, x is features and only apply fc layer
            only_feat: if True, only return features without fc layer

        Returns:
            logits or features or both
        """
        if only_fc:
            logits = self.fc(x)
            return logits

        features = self.extract(x)

        if only_feat:
            return features

        logits = self.fc(features)

        result_dict = {'logits': logits, 'feat': features}
        return result_dict


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


def lstm_classifier(num_classes=10, input_size=35, hidden_size=128, num_layers=2, **kwargs):
    """
    Create LSTM classifier

    Args:
        num_classes: number of output classes
        input_size: number of input features
        hidden_size: LSTM hidden size
        num_layers: number of LSTM layers
    """
    model = LSTMClassifier(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_classes=num_classes,
        bidirectional=False,
        **kwargs
    )
    return model


def bilstm_classifier(num_classes=10, input_size=35, hidden_size=128, num_layers=2, **kwargs):
    """
    Create Bidirectional LSTM classifier

    Args:
        num_classes: number of output classes
        input_size: number of input features
        hidden_size: LSTM hidden size
        num_layers: number of LSTM layers
    """
    model = LSTMClassifier(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_classes=num_classes,
        bidirectional=True,
        **kwargs
    )
    return model


def transformer_classifier(num_classes=10, input_size=35, d_model=128, nhead=4, num_layers=2, **kwargs):
    """
    Create Transformer classifier

    Args:
        num_classes: number of output classes
        input_size: number of input features
        d_model: transformer model dimension
        nhead: number of attention heads
        num_layers: number of transformer layers
    """
    model = TransformerClassifier(
        input_size=input_size,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        num_classes=num_classes,
        **kwargs
    )
    return model
