#' Simulate pathway adjacency matrices
#'
#' `sim_pathway()` creates non-overlapping simulated pathways over `p` features.
#' For each pathway, it samples `pathway_p` features and creates `n_edges`
#' candidate interaction edges among those features. It also sets the diagonal
#' entry to `1` for every feature that appears in at least one candidate
#' interaction.
#'
#' @param p Integer. Total number of features.
#' @param n_pathways Integer. Number of pathways to simulate.
#' @param pathway_p Integer. Number of features assigned to each pathway.
#' @param n_edges Integer. Number of candidate interaction edges to include in
#'   each pathway adjacency matrix.
#' @param seed Optional integer random seed used before simulation. Defaults to
#'   `NULL`.
#'
#' @return A list of `n_pathways` `p x p` symmetric adjacency matrices. Each
#'   matrix contains the candidate interaction edges for one pathway, with
#'   diagonal entries turned on for features included in at least one candidate
#'   interaction.
#'
#' @export
sim_pathway <- function(p,
                        n_pathways,
                        pathway_p,
                        n_edges,
                        seed = NULL) {

  if (!is.null(seed)) set.seed(seed)

  # all possible unique features
  available_features <- c(1:p)

  # sanity check: make sure we’re not asking for more unique edges than possible
  if (n_pathways*pathway_p > p) {
    stop("Not enough unique features to create non-overlapping pathways.")
  }

  pathways <- list(n_pathways)

  # initialize storage
  A_list <- list(n_pathways)
  A_imp_list <-  list(n_pathways)
  W_list <- list(n_pathways)
  start_idx <- 1

  for (g in seq_len(n_pathways)) {
    path_feature <- sort(sample(available_features, pathway_p))
    available_features <- setdiff(available_features, path_feature)

    path_edge <- combn(length(path_feature), 2, simplify = FALSE)
    path_edge_idx <- sample(seq_along(path_edge),n_edges)

    edges <- path_edge[path_edge_idx]

    # build adjacency matrices
    A <- matrix(0, p, p)
    for (e in edges) A[path_feature[e[1]], path_feature[e[2]]] <- 1
    A[!upper.tri(A)] <- 0
    A <- A + t(A)
    nodes <- unique(as.vector(which(A == 1, arr.ind = TRUE)))
    A[cbind(nodes, nodes)] <- 1

    A_list[[g]] <- A

  }

  return(A_list)
}
