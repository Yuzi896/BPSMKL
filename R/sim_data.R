#' Simulate data from pathway kernels
#'
#' `sim_data()` simulates a design matrix, pathway-specific important-effect
#' matrices, latent pathway functions, and a continuous response for a supplied
#' list of pathway adjacency matrices. For each pathway, it samples
#' `n_imp_edges` important interaction edges from the candidate edges in
#' `A_list`; when `n_imp_main > 0`, it also samples important main effects from
#' features that appear in the pathway. The response is generated from the
#' weighted sum of latent pathway effects plus Gaussian noise.
#'
#' @param A_list List of pathway adjacency matrices, usually returned by
#'   `sim_pathway()`. Each matrix should be a `p x p` matrix defining candidate
#'   main effects and interactions for one pathway.
#' @param n Integer. Number of observations to simulate.
#' @param n_imp_edges Integer. Number of candidate interaction edges to mark as
#'   important within each pathway.
#' @param pathway_weight Numeric vector of pathway weights. Its length should
#'   match `length(A_list)`; zero weights indicate inactive pathways.
#' @param sigma2 Numeric scalar. Residual variance used to generate `Y`.
#'   Defaults to `1`.
#' @param n_imp_main Integer. Number of important main effects to sample within
#'   each pathway. Defaults to `0`.
#' @param seed Optional integer random seed used before simulation. Defaults to
#'   `NULL`.
#'
#' @return A list with:
#' \describe{
#'   \item{`X`}{A scaled `n x p` simulated design matrix.}
#'   \item{`Y`}{A numeric response vector of length `n`.}
#'   \item{`A`}{The input list of pathway adjacency matrices.}
#'   \item{`A_imp`}{A list of `p x p` important-effect matrices used to
#'   generate the latent pathway effects.}
#' }
#'
#' @export
sim_data <- function(A_list,n,n_imp_edges,pathway_weight,sigma2=1,
                     n_imp_main=0,seed = NULL) {

  if (!is.null(seed)) set.seed(seed)

  L <- length(A_list)
  p <- dim(A_list[[1]])[1]

  gamma <- ifelse(pathway_weight == 0, 0, 1)
  A_imp_list = list()

  for (g in 1:L) {
    A = A_list[[g]]
    exist_edges = which(A==1&upper.tri(A),arr.ind = TRUE)
    imp_idx = sample(1:nrow(exist_edges),n_imp_edges)
    imp_edges = exist_edges[imp_idx, , drop = FALSE]

    A_imp <- matrix(0, p, p)
    for (e in seq_along(imp_idx)) A_imp[imp_edges[e,1],imp_edges[e,2]] <- 1
    A_imp[!upper.tri(A_imp)] <- 0
    A_imp <- A_imp + t(A_imp)

    # add some main effect
    if(n_imp_main > 0){
      path_feature = unique(c(which(A==1,arr.ind = TRUE)))
      A_imp_main = sample(path_feature,n_imp_main)
      diag(A_imp)[A_imp_main] <- 1
    }

    A_imp_list[[g]] <- A_imp*gamma[g]

  }

  X <- runif(n*p, min = 0, max = 1)
  X <- matrix(X, nrow = n,ncol = p)
  X <- scale(X)

  FX <- matrix(0, n, L)

  for(l in 1:L){

    idx <- extract_edges_fast(A_imp_list[[l]])
    K <- get_K_cpp(0, X, A_imp_list[[l]], c(1, 1), idx)

    # Sample fx from MVN(0, K).
    fx <- drop(t(chol(K + 1e-8 * diag(nrow(X)))) %*% rnorm(nrow(X)))
    # store results
    FX[, l] <- fx
  }

  Y <- drop(FX %*% pathway_weight + rnorm(n, sd = sqrt(sigma2)))

  list(
    X = X,
    Y = Y,
    A = A_list,
    A_imp = A_imp_list
  )

}
