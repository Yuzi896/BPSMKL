#' Summarize BPS-MKL MCMC results
#'
#' `res_summary()` summarizes posterior pathway and eta inclusion probabilities
#' from a fitted BPS-MKL result object. It always returns an `idx_res` data
#' frame with pathway labels, predictor index pairs, and estimated eta
#' probabilities. When simulated truth is supplied through `A_imp`, it also
#' returns pathway-level AUC values. When `Figure = TRUE` and `ggplot2` is
#' available, it also returns tile plots of estimated inclusion probabilities
#' and, when `A_imp` is supplied, true important effects.
#'
#' @param res Result list returned by `bps_mkl()` or `bps_mkl_app()`.
#' @param A_imp Optional list of `L` true important-effect matrices that
#'   contribute to the response variable. When supplied, `A_imp` is used as
#'   truth for AUC calculation and optional figures.
#' @param burnin Integer number of initial MCMC draws to discard. Defaults to
#'   `0`.
#' @param Figure Logical. If `TRUE` and `ggplot2` is available, return tile
#'   plots showing estimated eta inclusion probabilities and, when `A_imp` is
#'   supplied, true important effects. Defaults to `FALSE`.
#'
#' @return A list containing:
#' \describe{
#'   \item{`idx_res`}{A data frame with `pathway_id`, `idx1`, `idx2`,
#'   `estimated`, and `P_pathway`. If `A_imp` is supplied, it also contains
#'   `truth`.}
#'   \item{`auc_sim`}{A data frame with pathway-level AUC values. Returned only
#'   when `A_imp` is supplied.}
#'   \item{`Figure`}{A list of tile plots. Returned only when `Figure = TRUE`
#'   and `ggplot2` is available. If `A_imp` is supplied, tile plots of the true
#'   important effects are included.}
#' }
#'
#' @export
res_summary <- function(res,
                        A_imp = NULL,
                        burnin = 0, Figure = FALSE) {

  L <- length(res$eta_whole)
  N <- nrow(res$gamma_save)
  if (burnin < 0 || burnin >= N) {
    stop("burnin must be between 0 and nrow(res$gamma_save) - 1.", call. = FALSE)
  }
  keep <- seq.int(burnin + 1, N)

  if (is.null(p)) {
    p <- dim(res$eta_whole[[1]])[1]
  }

  has_truth <- !is.null(A_imp)
  gamma_prob <- numeric(L)
  idx_res_list <- vector("list", L)
  eta_prob <- vector("list", L)
  auc_values <- rep(NA, L)

  for (i in seq_len(L)) {
    gamma_draws <- res$gamma_save[keep, i]
    eta_draws <- res$eta_whole[[i]][keep, , drop = FALSE]
    active_eta <- rowSums(eta_draws) > 1
    gamma_prob[i] <- mean(gamma_draws * active_eta)

    eta_given_pathway <- eta_draws[gamma_draws == 1, , drop = FALSE]
    if (nrow(eta_given_pathway) == 0) {
      eta_est <- rep(0, ncol(eta_draws))
    } else {
      eta_est <- colMeans(eta_given_pathway)
    }

    idx <- as.data.frame(res$eta_idx[[i]])
    names(idx) <- c("idx1", "idx2")

    eta_mat_vec <- rep(0, p * p)
    for (kk in seq_len(nrow(idx))) {
      idx1 <- idx$idx1[kk]
      idx2 <- idx$idx2[kk]
      row_idx <- (idx1 - 1) * p + idx2
      row_idx_t <- idx1 + (idx2 - 1) * p
      eta_mat_vec[row_idx] <- eta_est[kk]
      eta_mat_vec[row_idx_t] <- eta_est[kk]
    }
    eta_prob[[i]] <- eta_mat_vec

    idx_res_i <- data.frame(
      pathway_id = i,
      idx1 = idx$idx1,
      idx2 = idx$idx2,
      estimated = eta_est,
      P_pathway = gamma_prob[i]
    )
    if (has_truth) {
      truth <- rep(0, nrow(idx))
      for (kk in seq_len(nrow(idx))) {
        truth[kk] <- A_imp[[i]][idx$idx1[kk], idx$idx2[kk]]
      }
      idx_res_i$truth <- truth

      if (length(unique(truth)) >= 2) {
        if (requireNamespace("pROC", quietly = TRUE)) {
          rocc <- pROC::roc(truth, eta_est, direction = "<", quiet = TRUE)
          auc_values[i] <- as.numeric(pROC::auc(rocc))
        } else {
          pos <- eta_est[truth == 1]
          neg <- eta_est[truth == 0]
          auc_values[i] <- NA
        }
      }
    }

    idx_res_list[[i]] <- idx_res_i
  }

  out <- list(idx_res = do.call(rbind, idx_res_list))

  if (has_truth) {
    out$auc_sim <- data.frame(pathway = seq_len(L), auc = auc_values)
  }

  if (isTRUE(Figure) &&
      requireNamespace("ggplot2", quietly = TRUE)) {

     figs <- vector("list", L)

    for (k in seq_len(L)) {
      idx_sub <- sort(unique(c(res$eta_idx[[k]])))
      mat_eta <- matrix(eta_prob[[k]], nrow = p, ncol = p)

      eta_df <- data.frame(
        expand.grid(Var1 = idx_sub, Var2 = idx_sub),
        value = as.vector(mat_eta[idx_sub, idx_sub])
      )
      eta_df$value <- ifelse(eta_df$Var1 > eta_df$Var2, NA, eta_df$value)

      p1 <- ggplot2::ggplot(
        eta_df,
        ggplot2::aes(factor(Var1), factor(Var2), fill = value)
      ) +
        ggplot2::geom_tile() +
        ggplot2::scale_fill_viridis_c(limits = c(0, 1),
                                      na.value = "grey80") +
        ggplot2::coord_fixed() +
        ggplot2::labs(
          title = paste0("Pathway ", k, ": Estimated Inclusion Probabilities (P = ", round(gamma_prob[k], 3), ")"),
          x = "Node i",
          y = "Node j"
        ) +
        ggplot2::theme_minimal()

      if (has_truth) {
        truth_df <- data.frame(
          expand.grid(Var1 = idx_sub, Var2 = idx_sub),
          value = as.vector(A_imp[[k]][idx_sub, idx_sub])
        )
        truth_df$value <- ifelse(truth_df$Var1 > truth_df$Var2, NA, truth_df$value)

        p2 <- ggplot2::ggplot(
          truth_df,
          ggplot2::aes(factor(Var1), factor(Var2), fill = factor(value))
        ) +
          ggplot2::geom_tile() +
          ggplot2::scale_fill_manual(
            values = c("0" = "white", "1" = "black"),
            na.value = "grey80"
          ) +
          ggplot2::coord_fixed() +
          ggplot2::labs(
            title = paste0("Truth for Pathway ", k),
            x = "Node i",
            y = "Node j"
          ) +
          ggplot2::theme_minimal() +
          ggplot2::theme(legend.position = "none")

        if (requireNamespace("patchwork", quietly = TRUE)) {
          figs[[k]] <- p1 + p2 + patchwork::plot_layout(guides = "collect")
        } else {
          figs[[k]] <- list(estimated = p1, truth = p2)
        }
      } else {
        figs[[k]] <- p1
      }
    }

    out$Figure <- figs
  }

  out
}
