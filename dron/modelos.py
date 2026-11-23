"""
Arquitectura común de la MLP y la PINN: 7 -> 64 -> 64 -> 32 -> 3, tanh.

Entrada: [roll, pitch, yaw, u_FL, u_FR, u_BL, u_BR] normalizada.
Salida:  [p, q, r] en k+1 normalizada.

El dropout va después de las dos primeras tanh (solo se usa en la MLP).
Los índices de self.red (0, 3, 6, 8) coinciden con los pesos guardados en
resultados/mlp.pt y resultados/pinn.pt.
"""
import torch.nn as nn


class RedDinamica(nn.Module):
    def __init__(self, dropout=0.0, entradas=7, salidas=3):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(entradas, 64), nn.Tanh(), nn.Dropout(dropout),
            nn.Linear(64, 64), nn.Tanh(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.Tanh(),
            nn.Linear(32, salidas),
        )

    def forward(self, x):
        return self.red(x)

    def pesos(self):
        """Matrices de pesos (sin sesgos), para la regularización L2."""
        return [m.weight for m in self.red if isinstance(m, nn.Linear)]
