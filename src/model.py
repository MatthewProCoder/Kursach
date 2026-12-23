import torch
import torch.nn as nn

class LSTMClassifier(nn.Module):

    def __init__(self, input_size=28, hidden_size=128, num_layers=1, num_classes=10, dropout=0.0, fc_hidden=128, num_fc_layers=2):
        super(LSTMClassifier, self).__init__()

        self.lstm = nn.LSTM(input_size=input_size,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)

        in_features = hidden_size
        layers = []

        for _ in range(num_fc_layers):
            layers.append(nn.Linear(in_features, fc_hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout))
            in_features = fc_hidden

        layers.append(nn.Linear(in_features, num_classes))

        self.dropout = nn.Dropout(p=dropout)

        #self.fc = nn.Linear(hidden_size, num_classes) - это удаляем

        self.head = nn.Sequential(*layers)


    def forward(self, x):
        output, (h_n, c_n) = self.lstm(x)
        last_layer_hidden = h_n[-1]
        x1 = self.dropout(last_layer_hidden)
        result_tensor = self.head(x1)
        return result_tensor
