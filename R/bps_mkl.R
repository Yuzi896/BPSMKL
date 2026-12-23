#' Run BPS-MKL from individual initial values
#'
#' `bps_mkl()` collects the individual initial values into the list expected by
#' the C++ sampler and then runs BPS-MKL algorithm.
#'
#' @param iterations Positive integer. Total number of main MCMC iterations.
#' @param burn Integer. Number of burn-in iterations used for proposal
#'   adaptation.
#' @param L Integer. Number of pathways.
#' @param As List of `L` numeric adjacency matrices. Each matrix defines the
#'   candidate main effects and interactions for one pathway.
#' @param Y Numeric response vector or `n x 1` matrix.
#' @param X Numeric `n x p` design matrix, with observations in rows and
#'   predictors in columns.
#' @param P_eta Numeric scalar. eta inclusion probability.
#' @param P_gamma Numeric scalar. gamma inclusion probability.
#' @param sigma2 Numeric scalar. initial residual variance.
#' @param lambdas Numeric vector of length `2 * L`, with interaction and
#'   main-effect bandwidths for each pathway.
#' @param betas Numeric vector of length `L` containing initial beta values.
#' @param gammas Numeric vector of length `L` containing initial gamma values.
#' @param Etas List of `L` initial network matrices. Each matrix gives the
#'   starting eta values for the candidate main effects and interactions in one
#'   pathway.
#' @param pilot_iteration Required integer. Number of beta pilot iterations.
#'   With `pseudo_mcmc = TRUE`, `0` skips the pilot and fixes all gammas at `1`.
#' @param pilot_burn Optional integer. Pilot burn-in. The default `NULL` uses
#'   `floor(pilot_iteration / 2)`; specify a value to override it. A positive
#'   pilot must retain at least two draws.
#' @param X_cov Optional numeric covariate matrix with `length(Y)` rows and
#'   full column rank. Defaults to `NULL`.
#' @param pseudo_mcmc Logical, default `TRUE`. Estimate beta pseudo-priors only
#'   when `TRUE` and both `pilot_iteration` and `iterations` are positive.
#'   If `FALSE`, skip the pilot and use `N(0, 1)` beta pseudo-priors.
#'
#' @return A list with MCMC draws and diagnostics:
#' \describe{
#'   \item{`gamma_save`}{An `iterations` by `L` matrix of gamma draws.}
#'   \item{`beta_save`}{An `iterations` by `L` matrix of beta draws.}
#'   \item{`beta_cov_save`}{An `iterations` by `ncol(X_cov)` matrix of
#'   covariate coefficient draws, included only for nonempty `X_cov`.}
#'   \item{`beta_pilot_save`}{A `pilot_iteration` by `L` matrix of all pilot
#'   beta draws. Included only when `pseudo_mcmc = TRUE`; empty for a zero pilot.}
#'   \item{`beta_pseudo_mean`}{An `L` by `1` numeric matrix of means of absolute
#'   pilot beta draws retained after `pilot_burn`. Included only when
#'   `pseudo_mcmc = TRUE`; empty for a zero pilot.}
#'   \item{`beta_pseudo_sd`}{An `L` by `1` numeric matrix of `1.5` times the
#'   standard deviations of absolute retained pilot beta draws. Included only when
#'   `pseudo_mcmc = TRUE`; empty for a zero pilot.}
#'   \item{`sigma_save`}{An `iterations` by `1` numeric matrix of sigma2 draws.}
#'   \item{`eta_whole`}{A list of `L` matrices storing eta draws for the
#'   candidate terms in each pathway.}
#'   \item{`eta_idx`}{A list of `L` two-column matrices giving the one-based
#'   predictor indices corresponding to the columns of `eta_whole`.}
#'   \item{`lambda_save`}{An `iterations` by `2 * L` matrix of lambda draws.}
#'   \item{`ll_save`}{An `iterations` by `1` numeric matrix of log-likelihood values.}
#'   \item{`time`}{Time used to run the algorithm, returned
#'   as a `difftime` object.}
#' }
#'
#' @examples
#' \dontrun{
#' set.seed(1)
#' L <- 3
#' n <- 100
#' p <- 50
#' sigma2 <- 1
#' beta <- c(0, 2, 2)
#' gamma <- ifelse(beta == 0, 0, 1)
#'
#' A <- sim_pathway(
#'   p = p,
#'   n_pathways = L,
#'   pathway_p = 10,
#'   n_edges = 15,
#'   seed = 1
#' )
#'
#' dat <- sim_data(
#'   A_list = A,
#'   n = n,
#'   n_imp_edges = 5,
#'   pathway_weight = beta,
#'   sigma2 = sigma2,
#'   n_imp_main = 2,
#'   seed = 1
#' )
#'
#' result <- bps_mkl(
#'   iterations = 5000,
#'   burn = 1000,
#'   L = L,
#'   As = dat$A,
#'   Y = dat$Y,
#'   X = dat$X,
#'   pilot_iteration = 1000,
#'   sigma2 = sigma2,
#'   betas = beta,
#'   gammas = gamma
#' )
#' }
#'
#' @export
bps_mkl <- function(iterations, burn, L, As, Y, X,
                    P_eta = 0.2,
                    P_gamma = 0.2,
                    sigma2 = 0.1,
                    lambdas = NULL,
                    betas = NULL,
                    gammas = NULL,
                    Etas = NULL,
                    pilot_iteration,
                    pilot_burn = NULL,
                    X_cov = NULL,
                    pseudo_mcmc = TRUE) {
  if (nrow(X) != length(Y)) {
    stop("Y must have length nrow(X).", call. = FALSE)
  }

  p <- ncol(X)
  if (length(As) != L) {
    stop("As must be a list of length L.", call. = FALSE)
  }

  # p_eta, p_gamma, active beta variance, sigma shape, sigma scale
  constants <- c(P_eta, P_gamma, 1, .1, .1)

  if (is.null(lambdas)) {
    lambdas <- rep(1, 2 * L)
  } else if (length(lambdas) != 2 * L) {
    stop("lambdas must have length 2 * L.", call. = FALSE)
  }

  if (is.null(gammas)) {
    gammas <- rbinom(L, size = 1, prob = 0.5)
  } else if (length(gammas) != L) {
    stop("gammas must have length L.", call. = FALSE)
  }

  if (is.null(betas)) {
    betas <- rnorm(L) * gammas
  } else if (length(betas) != L) {
    stop("betas must have length L.", call. = FALSE)
  }

  if (is.null(Etas)) {
    Etas <- vector("list", L)
    for (l in seq_len(L)) {
      Eta_l <- matrix(0, nrow = p, ncol = p)

      if (gammas[l] == 1) {
        Eta_l <- matrix(sample(c(0, 1), p * p, replace = TRUE), nrow = p, ncol = p)
        Eta_l[!upper.tri(Eta_l)] <- 0
        Eta_l <- Eta_l + t(Eta_l)
        Eta_l <- Eta_l * As[[l]]
      }

      diag(Eta_l) <- sample(c(0, 1), p, replace = TRUE)
      Etas[[l]] <- Eta_l
    }
  } else if (length(Etas) != L) {
    stop("Etas must be a list of length L.", call. = FALSE)
  }

  # check if diagonal element for each pathway has 1s
  for(l in 1:L){
    # if no nodes are one
    if(sum(diag(As[[l]]))==0){
      nodes = unique(c(which(As[[l]]==1,arr.ind = TRUE)))
      # force all the nodes appear at least once on edges being considered for importance analysis
      As[[l]][cbind(nodes, nodes)] <- 1
    }
  }

  inits <- list(constants, sigma2, lambdas, betas, gammas, Etas)

  start <- Sys.time()
  res <- run_mcmc(
    iterations = iterations,
    burn = burn,
    L = L,
    As = As,
    Y = Y,
    X = X,
    inits = inits,
    pilot_iterations = pilot_iteration,
    pilot_burn = pilot_burn,
    X_cov = X_cov,
    pseudo_mcmc = pseudo_mcmc
  )
  end <- Sys.time()

  res$time <- end - start
  res
}
