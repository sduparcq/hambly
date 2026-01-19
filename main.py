import numpy as np
import matplotlib.pyplot as plt


rng = np.random.default_rng(42)

dt = 0.001
t_steps = int(1/dt)
n_grp_stocks = 2000
n_total = 3 * n_grp_stocks

# stocks_b1 = np.linspace(0.1, 0.2, n_grp_stocks)
# stocks_b2 = np.linspace(0.6, 0.75, n_grp_stocks)
# stocks_b3 = np.linspace(1.1, 1.2, n_grp_stocks)
# stocks = np.concatenate([stocks_b1, stocks_b2, stocks_b3])


stocks_b1 = np.linspace(0.1, 0.2, n_grp_stocks)
stocks_b2 = np.linspace(0.57, 0.72, n_grp_stocks)
stocks_b3 = np.linspace(1.1, 1.15, n_grp_stocks)
stocks = np.concatenate([stocks_b1, stocks_b2, stocks_b3])


alpha = 1.45
b = 0.15
s = 0.15

mat = rng.normal(loc=0.0, scale=1.0, size=(n_total, t_steps))

rho = 0.2
n_total = 3 * n_grp_stocks

Sigma = np.full((n_total, n_total), rho)
np.fill_diagonal(Sigma, 1.0)

L = np.linalg.cholesky(Sigma)

mat_indep = rng.normal(loc=0.0, scale=1.0, size=(n_total, t_steps))

mat_correl = L @ mat_indep

vivants = np.ones(n_total, dtype=bool)
densites = np.zeros((100, t_steps))
bins = np.linspace(0, 1.2, 101)

for i in range(t_steps):
    if not np.any(vivants): break
    
    dW = np.sqrt(dt) * mat_correl[:, i]
    stocks[vivants] += b * dt + s * dW[vivants]

    nouveau_defaut = True
    while nouveau_defaut:
        mask_crash = (stocks <= 0) & (vivants == True)
        m = np.sum(mask_crash)
        
        if m > 0: 
            vivants[mask_crash] = False
            if np.any(vivants):
                stocks[vivants] -= alpha * (m / n_total)
        else:
            nouveau_defaut = False
            
    if np.any(vivants):
        hist, _ = np.histogram(stocks[vivants], bins=bins, density=True)
        densites[:, i] = hist * (np.sum(vivants) / n_total)

plt.figure(figsize=(10, 6))
plt.imshow(densites, aspect='auto', origin='lower', extent=[0, 1, 0, 1.2], cmap='hot')

plt.colorbar(label='Intensité de la densité $V_t(x)$')
plt.xlabel('Temps $t$')
plt.ylabel('Espace (Distance au défaut $X$)')
plt.title('Simulation du système de particules avec Blow-ups contagieux')
plt.show()


