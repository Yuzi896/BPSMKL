set.seed(1)
N <- 50
burnin <- 10
L <- 3
n <- 100
p <- 50
sigma2 <- 1
beta <- c(0, 2, 2)
gamma <- ifelse(beta == 0, 0, 1)

A <- sim_pathway(
  p = p,
  n_pathways = L,
  pathway_p = 10,
  n_edges = 15,
  seed = 1
)

data = sim_data(A,n,n_imp_edges = 5,pathway_weight = beta,sigma2=sigma2,n_imp_main = 0)

result <- bps_mkl(
  iterations = N,
  burn = burnin,
  L = L,
  As = A,
  Y = data$Y,
  X = data$X,
  sigma2 = sigma2,
  betas = beta,
  gammas = gamma
)

res_summary(result,A_imp = data$A_imp, Figure=TRUE)

# # Nyström approximate
# result1 <- bps_mkl_app(
#   iterations = N,
#   burn = burnin,
#   L = L,
#   As = A,
#   Y = Y,
#   X = X,
#   m = 50,
#   sigma2 = sigma2,
#   betas = beta,
#   gammas = gamma,
#   Etas = A_imp
# )


