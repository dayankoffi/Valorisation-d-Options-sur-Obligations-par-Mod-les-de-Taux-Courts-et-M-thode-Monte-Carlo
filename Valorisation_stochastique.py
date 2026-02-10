"""On se situe dans le cadre du modèle de Vasicek, avec 
a=0,1, b=0,04, σ=0,01 dans l’univers risque neutre.  

Quel est le prix d’une obligation ZC de maturité 5 ans, de nominal (valeur de remboursement) 1 euro avec un taux court initial de 1% ?    

Quel est le taux de rendement actuariel associé à ce prix ? Commentez"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Paramètres Ex 1

a, b, sigma, r0 = 0.1, 0.04, 0.01, 0.01
T = 5

# 1. Calcul des coefficients B et A pour Vasicek

B_v = (1 - np.exp(-a * T)) / a
A_v = np.exp( (b - (sigma**2 / (2 * a**2))) * (B_v - T) - (sigma**2 / (4 * a)) * (B_v**2) )

# 2. Prix du Zéro-Coupon

prix_zc_v = A_v * np.exp(-B_v * r0)

# 3. Taux de rendement actuariel (Yield)

yield_v = -np.log(prix_zc_v) / T

print(f"Prix ZC (Vasicek) : {prix_zc_v:.4f} €")
print(f"Taux actuariel : {yield_v:.2%}")

#le prix de l'obligation zéro-coupon est de 0,9227 € et le taux de rendement actuariel est de 1,61%. Ce résultat s'explique par 
#la dynamique de retour à la moyenne du modèle de Vasicek : le taux court initial (1%) étant inférieur à la cible de long terme
#(b = 4%), le modèle anticipe une hausse graduelle des taux sur 5 ans. Cette remontée attendue des taux exerce une pression à la baisse sur le prix de l'obligation, 
# ce qui porte mécaniquement son rendement actuariel (1,61%) à un niveau supérieur au taux court de départ.

"""Reprendre les données de l’exercice 1 et calculer le prix du ZC à 5 ans et son taux de rendement actuariel en appliquant les formules du modèle de Cox-Ingersol et Ross (CIR).  

Comparez les résultats avec ceux de l’exercice 1."""

# Paramètres identiques à l'Ex 1

gamma = np.sqrt(a**2 + 2 * sigma**2)
den = 2 * gamma + (a + gamma) * (np.exp(gamma * T) - 1)

B_cir = 2 * (np.exp(gamma * T) - 1) / den
A_cir = ((2 * gamma * np.exp((a + gamma) * T / 2)) / den)**(2 * a * b / sigma**2)

prix_zc_cir = A_cir * np.exp(-B_cir * r0)
yield_cir = -np.log(prix_zc_cir) / T

print(f"Prix ZC (CIR) : {prix_zc_cir:.4f} €")
print(f"Taux actuariel (CIR) : {yield_cir:.2%}")
#Dans le modèle CIR, le prix du ZC est de 0,9213 € pour un taux actuariel de 1,64%. Comparé à Vasicek (0,9227 € ; 1,61%), le modèle CIR affiche un prix légèrement plus faible et un rendement plus élevé.
#  Cette différence s'explique par la structure de la volatilité : dans CIR, l'aléa augmente avec le niveau des taux, ce qui intègre une distribution de probabilité différente 
# et empêche mathématiquement les taux de devenir négatifs, contrairement au modèle de Vasicek

"""On se situe dans le cadre du modèle de Vasicek, avec 
a=1, b=0,06, σ=0,02

Le taux initial est à 2%.   

Calculer le prix d’un Call européen à 1 an, de prix d’exercice 90 euros, sur une obligation zéro-coupon de nominal 100 euros (valeur de remboursement) et d’échéance 3 ans. 

En déduire le prix du Put de mêmes caractéristiques que le Call. """

# Paramètres Exo 3

a3, b3, sigma3, r03 = 1.0, 0.06, 0.02, 0.02
T_opt, S_zc, K, Nom = 1.0, 3.0, 90.0, 100.0

# Prix des ZC nécessaires : P(0,1) et P(0,3)

def get_vasicek_price(tau, r_start):
    B = (1 - np.exp(-a3 * tau)) / a3
    A = np.exp((b3 - (sigma3**2 / (2 * a3**2))) * (B - tau) - (sigma3**2 / (4 * a3)) * (B**2))
    return A * np.exp(-B * r_start)

P01 = get_vasicek_price(T_opt, r03)
P03 = get_vasicek_price(S_zc, r03)

# Volatilité de l'option (sigma_p)

sigma_p = (sigma3 / a3) * (1 - np.exp(-a3 * (S_zc - T_opt))) * np.sqrt((1 - np.exp(-2 * a3 * T_opt)) / (2 * a3))

# Formule de Jamshidian (type Black-Scholes)

h = (1 / sigma_p) * np.log((Nom * P03) / (K * P01)) + (sigma_p / 2)
call_price = Nom * P03 * norm.cdf(h) - K * P01 * norm.cdf(h - sigma_p)
put_price = call_price - (Nom * P03 - K * P01) # Parité Call-Put

print(f"Prix du Call : {call_price:.4f} €")
print(f"Prix du Put : {put_price:.4f} €")

#le prix du Call sur zéro-coupon est de 0,3273 € et celui du Put est de 0,4688 €. Le Put est plus cher que le Call car,
#  avec un taux initial (2%) très inférieur à la moyenne de long terme (6%), le modèle de Vasicek anticipe une hausse des taux, ce qui augmente la probabilité 
# que le prix de l'obligation baisse en dessous du strike de 90 €. Ces deux prix respectent rigoureusement la relation de parité Call-Put adaptée aux obligations.

"""1.Reprendre les données de l’exercice 3 et proposer une méthode alternative de pricing du Call sur le zero-coupon en utilisant des simulations de Monte Carlo. 

Il vous faut maintenant calculer le prix du Call comme l’espérance de la valeur actualisée de son Payoff. L’exercice sera simplifié en retenant un taux d’actualisation constant identique au taux de rendement actuariel du zéro-coupon. 

 Vous comparez les résultats obtenus avec ceux de l’exercice 3 et discuterez la pertinence de la méthode de l’exercice 4.

"""

M = 50000 
N = 252 # pas journaliers
dt = T_opt / N
rates = np.full((M, N + 1), r03)

# Simulation des taux (Modèle de Vasicek)

for t in range(1, N + 1):
    z = np.random.normal(0, 1, M)
    rates[:, t] = rates[:, t-1] + a3 * (b3 - rates[:, t-1]) * dt + sigma3 * np.sqrt(dt) * z

# Prix du ZC au temps T=1 (maturité résiduelle = 2 ans)

tau_res = S_zc - T_opt
B_res = (1 - np.exp(-a3 * tau_res)) / a3
A_res = np.exp((b3 - (sigma3**2 / (2 * a3**2))) * (B_res - tau_res) - (sigma3**2 / (4 * a3)) * (B_res**2))
P_T_S = A_res * np.exp(-B_res * rates[:, -1]) * Nom

# Payoff du Call
payoffs = np.maximum(P_T_S - K, 0)

# 4.2 Actualisation simplifiée par le taux actuariel constant du ZC à 1 an

yield_P01 = -np.log(P01) / T_opt
call_mc = np.mean(payoffs) * np.exp(-yield_P01 * T_opt)

print(f"Prix Call (Monte Carlo simplifié) : {call_mc:.4f} €")

#  GRAPHIQUES 
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(rates[:20].T)
plt.title("Simulation du Taux Court (r)")
plt.subplot(1, 2, 2)
plt.hist(P_T_S, bins=50, color='gold', edgecolor='black')
plt.axvline(K, color='red', label='Strike (90)')
plt.title("Distribution du prix du ZC à T=1")
plt.legend()
plt.show()

#le prix du Call obtenu par simulation de Monte Carlo est de 0,3244 €. Ce résultat est très proche du prix théorique de 0,3273 € 
# calculé à l'exercice 3, ce qui valide la convergence de la méthode numérique vers la solution analytique de Vasicek.
#La pertinence de cette méthode de Monte Carlo réside dans sa flexibilité, car elle permet de modéliser des produits dérivés 
# complexes dont le payoff dépend de toute la trajectoire des taux.