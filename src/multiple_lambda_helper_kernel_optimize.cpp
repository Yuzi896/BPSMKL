#include <RcppArmadillo.h>
#include <Rcpp.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <memory>
#include <utility>
// [[Rcpp::depends(RcppArmadillo)]]

using namespace arma;
using namespace Rcpp;

namespace bpsmkl_nystrom {

struct NysKernel {
  arma::mat C;   // (n-m) x m, K(X, landmarks)
  arma::mat W;   // m x m, K(landmarks, landmarks)
  mutable std::shared_ptr<const arma::mat> factor;
};

const arma::mat& ensure_nys_factor(
    const NysKernel& kernel,
    arma::uword n,
    const arma::uvec& landmark_idx,
    const arma::uvec& non_landmark_idx
) {
  if (!kernel.factor) {
    arma::mat Wj = kernel.W;
    arma::mat Lw;
    bool ok = arma::chol(Lw, Wj, "lower");
    if (!ok) {
      double jitter = 1e-8;
      for (int t = 0; t < 8 && !ok; ++t) {
        Wj.diag() += jitter;
        ok = arma::chol(Lw, Wj, "lower");
        jitter *= 10.0;
      }
      if (!ok) {
        Rcpp::stop("Cholesky failed for Nyström W matrix.");
      }
    }
    arma::mat C(n, kernel.W.n_rows, arma::fill::zeros);
    C.rows(landmark_idx) = kernel.W;
    C.rows(non_landmark_idx) = kernel.C;
    arma::mat Ut = arma::solve(arma::trimatl(Lw), C.t());
    kernel.factor = std::make_shared<arma::mat>(Ut.t());
  }
  return *kernel.factor;
}

void ProgressBar(int cur, int total, int step = 10)
{
  if (cur % step != 0 && cur < total)
    return; // print every 'step' iters
  int console_width = 80;
  int bar_width = console_width - 20;
  
  int n_equals = std::min(static_cast<int>((static_cast<double>(cur) / total) * bar_width), bar_width);
  int n_space = bar_width - n_equals;
  
  static const char spinny[] = {'-', '\\', '|', '/'};
  char spinny_thing = spinny[n_equals % 4];
  
  std::string status = (cur >= total) ? "  Done   \n\n" : "  Loading";
  if (cur >= total)
    spinny_thing = '+';
  
  Rcpp::Rcout << "\r[" << std::string(n_equals, '=') << std::string(n_space, '-') << "]  "
              << spinny_thing << status << std::flush;
}

List cal_post(vec gammas, vec betas, double sigma2, List K_list, int L, vec Y)
{
  
  // double log_prior = 0;
  
  int n = Y.n_rows; // number of observations
  vec J(Y.size(), fill::ones);
  mat K_whole(n, n, fill::zeros);
  
  for (int l = 0; l < L; l++)
  {
    mat K = as<mat>(K_list[l]);
    K = (gammas[l] * pow(betas[l], 2)) * K;
    K_whole += K;
  }
  
  mat cov = K_whole + sigma2 * eye(n, n); // kernel is important
  
  // sample for Y
  vec mu = 0 * J;
  vec sample_y = mvnrnd(mu, cov);
  
  return List::create(
    _["Y"] = sample_y);
}


// // [[Rcpp::export]]
// double cal_lik(const vec& gammas,
//                const vec& betas,
//                const vec& Y,
//                const vec& constants,
//                // const std::vector<arma::mat>& K_cache, 
//                const std::vector<NysKernel>& K_cache,
//                int L,
//                double sigma2)
// {
// 
//   const arma::uword n = Y.n_elem;
//   // const arma::uword L = K_list.size();
// 
//   if (gammas.n_elem != L || betas.n_elem != L) {
//     Rcpp::stop("gammas, betas, and K_list must have the same length.");
//   }
//   if (sigma2 <= 0.0) {
//     Rcpp::stop("sigma2 must be positive.");
//   }
//  
//   arma::mat cov(n, n, fill::zeros);
//  
//   for (arma::uword l = 0; l < L; ++l) {
//     const arma::mat& K = K_cache[l];
//     
//     if (K.n_rows != n || K.n_cols != n) {
//       Rcpp::stop("Each matrix in K_list must be n x n.");
//     }
//     
//     const double scale = gammas[l] * betas[l] * betas[l];
//     if (scale != 0.0) {
//       cov += scale * K;
//       
//     }
//   }
//   
//   cov.diag() += sigma2;
//   arma::mat cholcov;
//   bool ok = arma::chol(cholcov, cov, "lower");
//   
//   if (!ok) {
//     double jitter = 1e-10;
//     for (int i = 0; i < 6 && !ok; ++i) {
//       cov.diag() += jitter;
//       ok = arma::chol(cholcov, cov, "lower");
//       jitter *= 10.0;
//     }
//     if (!ok) {
//       // Rcout << gammas << " " << betas << endl;
//       // const arma::mat& K = K_cache[0];
//       // Rcout <<  K << endl;
//       
//       Rcpp::stop("Cholesky decomposition failed in cal_lik().");
//     } 
//   }
// 
//   const double log_det_cov = 2.0 * sum(log(cholcov.diag()));
//   const double log_const = -0.5 * static_cast<double>(n) * std::log(2.0 * M_PI) - 0.5 * log_det_cov;
//   
//   arma::vec resid = Y;
//   
//   const arma::vec z = solve(trimatl(cholcov), resid);
//   const double quadratic_form = dot(z, z);
//   
//   return log_const - 0.5 * quadratic_form;
// }


using NysKernelPtr = std::shared_ptr<const NysKernel>;
using NysKernelCache = std::vector<NysKernelPtr>;
using NysMatrixPtr = std::shared_ptr<const arma::mat>;

struct NysTerms {
  std::vector<NysKernelPtr> values;
  explicit NysTerms(int size) : values(size) {}
};

struct NysParts {
  std::shared_ptr<NysTerms> G;
  std::shared_ptr<NysTerms> M;
};

struct WeightedNysBlock {
  double scale = 0.0;
  NysMatrixPtr factor;
  NysMatrixPtr weighted;
};

struct NysCovarianceState {
  NysMatrixPtr U;
  NysMatrixPtr gram;
  arma::mat LB;
  double log_det = 0.0;
  double ridge = 1.0;
};

struct NysCovarianceCache {
  std::vector<WeightedNysBlock> blocks;
  std::shared_ptr<const NysCovarianceState> accepted;
  std::shared_ptr<const NysCovarianceState> proposed;
  double accepted_quad = 0.0;
  double proposed_quad = 0.0;

  explicit NysCovarianceCache(int L) : blocks(L) {}

  void accept() {
    if (proposed) {
      accepted = std::move(proposed);
      accepted_quad = proposed_quad;
    }
  }

  void reject() { proposed.reset(); }

  double current_likelihood(arma::uword n, double sigma2) const {
    const double log_det = static_cast<double>(n) * std::log(sigma2) + accepted->log_det;
    const double quad = accepted_quad;
    return -0.5 * static_cast<double>(n) * std::log(2.0 * M_PI)
      -0.5 * log_det -0.5 * quad;
  }
};

std::shared_ptr<const NysCovarianceState> build_nys_covariance(
    const arma::vec& gammas, const arma::vec& betas,
    const NysKernelCache& kernels, const arma::uvec& landmark_idx,
    const arma::uvec& non_landmark_idx, int L, arma::uword n,
    double sigma2, NysCovarianceCache* covariance, bool variance_only = false)
{
  auto state = std::make_shared<NysCovarianceState>();
  if (variance_only && covariance) {
    state->U = covariance->accepted->U;
    state->gram = covariance->accepted->gram;
  } else {
    int r_total = 0;
    for (int l = 0; l < L; ++l) {
      if (gammas[l] * betas[l] * betas[l] > 0.0) r_total += kernels[l]->W.n_rows;
    }
    arma::mat U(n, r_total, arma::fill::zeros);
    int col_start = 0;
    for (int l = 0; l < L; ++l) {
      const double scale = gammas[l] * betas[l] * betas[l];
      if (scale <= 0.0) continue;
      const arma::mat& factor = ensure_nys_factor(*kernels[l], n, landmark_idx, non_landmark_idx);
      NysMatrixPtr weighted;
      WeightedNysBlock* block = covariance ? &covariance->blocks[l] : nullptr;
      if (block && block->factor == kernels[l]->factor && block->scale == scale) {
        weighted = block->weighted;
      } else {
        auto value = std::make_shared<arma::mat>(factor);
        (*value) *= std::sqrt(scale);
        weighted = std::move(value);
        if (block) {
          block->scale = scale;
          block->factor = kernels[l]->factor;
          block->weighted = weighted;
        }
      }
      U.cols(col_start, col_start + weighted->n_cols - 1) = *weighted;
      col_start += weighted->n_cols;
    }
    state->U = std::make_shared<arma::mat>(std::move(U));
    if (r_total > 0) {
      state->gram = std::make_shared<arma::mat>(state->U->t() * (*state->U));
    }
  }
  const arma::uword r_total = state->U->n_cols;
  if (r_total > 0) {
    arma::mat B = arma::eye(r_total, r_total) + (*state->gram) / sigma2;
    bool ok = arma::chol(state->LB, B, "lower");
    if (!ok) {
      double jitter = 1e-8;
      for (int t = 0; t < 8 && !ok; ++t) {
        B.diag() += jitter;
        state->ridge += jitter;
        ok = arma::chol(state->LB, B, "lower");
        jitter *= 10.0;
      }
      if (!ok) Rcpp::stop("Cholesky failed for Woodbury B matrix.");
    }
    state->log_det = 2.0 * arma::sum(arma::log(state->LB.diag()));
  }
  return state;
}

double cal_lik_nys(
    const arma::vec& gammas,
    const arma::vec& betas,
    const arma::vec& Y,
    const NysKernelCache& K_cache,
    const arma::uvec& landmark_idx,
    const arma::uvec& non_landmark_idx,
    int L,
    double sigma2,
    NysCovarianceCache* covariance = nullptr,
    bool variance_only = false
) {
  const arma::uword n = Y.n_elem;
  if (sigma2 <= 0.0) Rcpp::stop("sigma2 must be positive.");
  const auto state = build_nys_covariance(gammas, betas, K_cache, landmark_idx,
    non_landmark_idx, L, n, sigma2, covariance, variance_only);
  const arma::mat& U = *state->U;
  const arma::mat& LB = state->LB;
  if (covariance) covariance->proposed = state;
  if (U.n_cols == 0) {
    double log_det = static_cast<double>(n) * std::log(sigma2);
    double quad = arma::dot(Y, Y) / sigma2;
    if (covariance) covariance->proposed_quad = quad;
    return -0.5 * static_cast<double>(n) * std::log(2.0 * M_PI)
      -0.5 * log_det -0.5 * quad;
  }
  double log_det = static_cast<double>(n) * std::log(sigma2) + state->log_det;
  arma::vec v = U.t() * Y;
  arma::vec z = arma::solve(arma::trimatl(LB), v);
  double quad = arma::dot(Y, Y) / sigma2 - arma::dot(z, z) / (sigma2 * sigma2);
  if (covariance) covariance->proposed_quad = quad;
  double loglik =
    -0.5 * static_cast<double>(n) * std::log(2.0 * M_PI)
    -0.5 * log_det
    -0.5 * quad;
  return loglik;
}

void update_beta_cov(arma::vec& beta_cov,
                     arma::vec& residual,
                     double& ll,
                     const arma::vec& Y,
                     const arma::mat& X_cov,
                     double sigma2,
                     NysCovarianceCache& covariance)
{
  if (!std::isfinite(sigma2) || sigma2 <= 0.0) {
    Rcpp::stop("sigma2 must be finite and positive.");
  }
  const arma::uword n = Y.n_elem;
  const arma::mat& U = *covariance.accepted->U;
  const arma::uword r_total = U.n_cols;

  const double sqrt_sigma = std::sqrt(sigma2);
  const arma::mat Z = arma::join_rows(X_cov, Y);
  arma::mat augmented;
  const arma::mat& LB = covariance.accepted->LB;
  const double log_det_K = covariance.accepted->log_det;
  if (r_total == 0) {
    augmented = Z / sqrt_sigma;
  } else {
    const double ridge = covariance.accepted->ridge;
    const arma::mat V = U / sqrt_sigma;
    const arma::mat z = arma::solve(arma::trimatl(LB), V.t() * Z);
    const arma::mat weights = arma::solve(arma::trimatu(LB.t()), z);
    // [Z - V*weights; sqrt(ridge)*weights]^T times itself is Z^T H^-1 Z.
    augmented = arma::join_cols(Z - V * weights, std::sqrt(ridge) * weights) / sqrt_sigma;
  }

  arma::mat Q, R;
  if (!arma::qr_econ(Q, R, augmented.cols(0, X_cov.n_cols - 1))) {
    Rcpp::stop("QR decomposition failed for covariance-whitened X_cov.");
  }
  const arma::vec score = Q.t() * augmented.col(X_cov.n_cols)
    + arma::randn<arma::vec>(X_cov.n_cols);
  if (!arma::solve(beta_cov, arma::trimatu(R), score, arma::solve_opts::no_approx)) {
    Rcpp::stop("The flat-prior beta_cov conditional requires full-column-rank X_cov.");
  }
  residual = Y - X_cov * beta_cov;

  double quad = arma::dot(residual, residual) / sigma2;
  if (r_total > 0) {
    const arma::vec z = arma::solve(arma::trimatl(LB), U.t() * residual);
    quad -= arma::dot(z, z) / (sigma2 * sigma2);
  }
  covariance.accepted_quad = quad;
  const double log_det = static_cast<double>(n) * std::log(sigma2) + log_det_K;
  ll = -0.5 * static_cast<double>(n) * std::log(2.0 * M_PI)
    -0.5 * log_det - 0.5 * quad;
}

// The function below is for calculating the kernel function

// xmi - xm'i
mat sqdist_sym_1d(const vec& x){
  const int N = x.n_elem;
  mat D(N,N, arma::fill::zeros);
  
  // D = -2.0 * (x * x.t());
  // arma::vec x2 = arma::square(x);
  // D.each_col() += x2;
  // D.each_row() += x2.t();
  
  arma::vec x2 = arma::square(x);
  D = arma::repmat(x2, 1, N) +
    arma::repmat(x2.t(), N, 1) -
    2.0 * (x * x.t());
  
  return D;
}

// K12 (mxn)
arma::mat sqdist_cross_1d(const arma::vec& x, 
                          const arma::uvec& landmark_idx,
                          const arma::uvec& non_landmark_idx) {
  arma::vec z = x.elem(landmark_idx);
  arma::vec x1 = x.elem(non_landmark_idx);
  arma::vec x2 = arma::square(x1);
  arma::vec z2 = arma::square(z);
  
  arma::mat D =
    arma::repmat(x2, 1, z.n_elem) +
    arma::repmat(z2.t(), x1.n_elem, 1) -
    2.0 * (x1 * z.t());
  
  return D; //n_non x m
}

inline const arma::mat& ensure_dsq_cross(
    int j,
    const arma::mat& X,
    const arma::uvec& landmark_idx,
    const arma::uvec& non_landmark_idx,
    std::vector<arma::mat>& Dcross_cache,
    std::vector<unsigned char>& have_cross
) {
  if (have_cross[j] == 0) {
    Dcross_cache[j] = sqdist_cross_1d(X.col(j), landmark_idx,non_landmark_idx);
    have_cross[j] = 1;
  }
  return Dcross_cache[j];
}

inline const arma::mat& ensure_dsq_landmark(
    int j,
    const arma::mat& X,
    const arma::uvec& landmark_idx,
    std::vector<arma::mat>& Dland_cache,
    std::vector<unsigned char>& have_land
) {
  if (have_land[j] == 0) {
    arma::vec xj = arma::vec(X.col(j));
    arma::vec z = xj.elem(landmark_idx);
    Dland_cache[j] = sqdist_sym_1d(z);
    have_land[j] = 1;
  }
  return Dland_cache[j];
}

inline arma::mat interaction_kernel_1d(const arma::mat& Dsq,
                                       const arma::vec& left2,
                                       const arma::vec& right2,
                                       double lambda0)
{
  const double correction_scale =
    std::sqrt(lambda0 * (lambda0 + 2.0)) / (lambda0 + 1.0);
  const arma::mat sum_x2 = arma::repmat(left2, 1, right2.n_elem) +
    arma::repmat(right2.t(), left2.n_elem, 1);
  return arma::exp((-0.5 / lambda0) * Dsq) -
    correction_scale * arma::exp((-0.5 / (lambda0 + 1.0)) * sum_x2);
}

inline arma::mat interaction_kernel_1d(const arma::mat& Dsq,
                                       const arma::vec& x2,
                                       double lambda0)
{
  return interaction_kernel_1d(Dsq, x2, x2, lambda0);
}

NysKernel interaction_kernel_blocks(int a, int b,
    const arma::mat& X, double lambda0,
    const arma::uvec& landmark_idx, const arma::uvec& non_landmark_idx,
    const arma::mat& Dca, const arma::mat& Dcb,
    const arma::mat& Dla, const arma::mat& Dlb)
{
  const arma::vec xa = X.col(a);
  const arma::vec xb = X.col(b);
  const arma::vec za2 = arma::square(xa.elem(landmark_idx));
  const arma::vec zb2 = arma::square(xb.elem(landmark_idx));
  const arma::vec xa2 = arma::square(xa.elem(non_landmark_idx));
  const arma::vec xb2 = arma::square(xb.elem(non_landmark_idx));
  NysKernel out;
  out.C = interaction_kernel_1d(Dca, xa2, za2, lambda0) %
    interaction_kernel_1d(Dcb, xb2, zb2, lambda0);
  out.W = interaction_kernel_1d(Dla, za2, lambda0) %
    interaction_kernel_1d(Dlb, zb2, lambda0);
  return out;
}

NysKernel get_K_nys_fast(
    int update,
    const arma::mat& X,
    const arma::vec& Eta,
    const arma::vec& lambda,
    const Rcpp::IntegerMatrix& idx,
    const arma::uvec& landmark_idx,
    const arma::uvec& non_landmark_idx,
    std::vector<arma::mat>& Dcross_cache,
    std::vector<arma::mat>& Dland_cache,
    std::vector<unsigned char>& have_cross,
    std::vector<unsigned char>& have_land,
    int eta = -1,
    const int k_update = -1
) {
  const int m = landmark_idx.n_elem;
  const int mn = non_landmark_idx.n_elem;
  
  arma::vec Eta_work = Eta;

  if (update == 1 && k_update >= 0) {
    Eta_work(k_update) = eta;
  }
  
  NysKernel out;
  out.C.zeros(mn, m);
  out.W.zeros(m, m);
  
  // if no edge exists, just the diagnals on the square matrix will be adding the jadder
  if (arma::accu(Eta_work) == 0) {
    out.W.eye(m, m);
    out.W *= 1e-8;
    return out;
  }

  // now we look at if there exist some edge connection
  const double inv_lambda1 = 1.0 / lambda(1);
  

  const int Ninteraction = idx.nrow();
  
  for (int k = 0; k < Ninteraction; ++k) {
    int a = idx(k, 0);
    int b = idx(k, 1);

    if (Eta_work(k) == 1) {
      // (xim-xim')^2(xjm-xjm')^2
      if (a != b) {
        const arma::mat& Dca = ensure_dsq_cross(
          a, X, landmark_idx,non_landmark_idx, Dcross_cache, have_cross
        );
        const arma::mat& Dcb = ensure_dsq_cross(
          b, X, landmark_idx,non_landmark_idx, Dcross_cache, have_cross
        );
      
        const arma::mat& Dla = ensure_dsq_landmark(
          a, X, landmark_idx, Dland_cache, have_land
        );
        const arma::mat& Dlb = ensure_dsq_landmark(
          b, X, landmark_idx, Dland_cache, have_land
        );
      
        const NysKernel G = interaction_kernel_blocks(
          a, b, X, lambda(0), landmark_idx, non_landmark_idx, Dca, Dcb, Dla, Dlb);
        out.C += G.C;
        out.W += G.W;
    
      } else {
        // (xim-xjm)^2
        const arma::mat& Dc = ensure_dsq_cross(
          a, X, landmark_idx,non_landmark_idx, Dcross_cache, have_cross
        );
      
        const arma::mat& Dl = ensure_dsq_landmark(
          a, X, landmark_idx, Dland_cache, have_land
        );
      
        out.C += arma::exp(-0.5 * inv_lambda1 * Dc);
        out.W += arma::exp(-0.5 * inv_lambda1 * Dl);
      }
    }
    
  }



  // out.W = 0.5 * (out.W + out.W.t());
  // out.W.diag() += 1e-8;
  
  return out;
}


// we create a memory holder, if (xmi-xm'i) is not being compute, we compute, else we reuse
inline const mat& ensure_dsq(
    int j,
    const mat& X,
    std::vector<mat>& Dsq_cache,
    std::vector<unsigned char>& have_dsq
) {
  if (have_dsq[j]==0) {
    Dsq_cache[j] = sqdist_sym_1d(X.col(j));
    have_dsq[j] = 1;
  }
  return Dsq_cache[j];
}

// arma::mat get_K_fast(int update,
//                 const arma::mat& X,
//                 const arma::mat& W,
//                 const arma::vec& Eta,
//                 const arma::vec& lambda,
//                 const Rcpp::IntegerMatrix& idx,
//                 std::vector<arma::mat>& Dsq_cache,
//                 std::vector<unsigned char>& have_dsq,
//                 int eta = -1,
//                 // int i = -1,
//                 // int j = -1
//                 const int l = -1)
// {
//   const int N = X.n_rows;
//   // const int P = X.n_cols;
// 
//   // arma::mat Eta_work = Eta;   // local copy
//   // if (update == 1 && i >= 0 && j >= 0) {
//   //   Eta_work(j, i) = Eta_work(i, j) = eta;
//   // }
//   
//   arma::vec Eta_work = Eta;   // local copy
//   if (update == 1 && l >= 0) {
//     Eta_work(l) = eta;
//   }
//   
//   if (arma::accu(Eta_work) == 0) {
//     arma::mat out(N, N, arma::fill::zeros);
//     out.diag().fill(1e-8);
//     return out;
//   }
//   
//   int n_const_interactions = 0;
//   int n_const_main = 0;
//   
//   arma::mat G(N, N, arma::fill::zeros);
//   arma::mat M(N, N, arma::fill::zeros);
// 
//   const double inv_lambda0 = 1.0 / lambda(0);
//   const double inv_lambda1 = 1.0 / lambda(1);
//   
//   const int Ninteraction = idx.nrow();
//   
//   for (int k = 0; k < Ninteraction; ++k) {
//     int a = idx(k, 0);
//     int b = idx(k, 1);
// 
//     // if(Eta_work(a,b) == 1){
//     if(Eta_work(k) == 1){
//       if(a != b){
//         const mat& Dsqa = ensure_dsq(a, X, Dsq_cache, have_dsq);
//         const mat& Dsqb = ensure_dsq(b, X, Dsq_cache, have_dsq);
//         G += arma::exp((-0.5 * inv_lambda0) * (Dsqa + Dsqb));
//       }else{
//         // calculate Xmi-Xm'i
//         const mat& Dsq = ensure_dsq(a,X,Dsq_cache,have_dsq);
//         M += arma::exp(-0.5 * inv_lambda1 * Dsq);
//       }
//     }
//     
//     // if non-important then exp(0)=1
//     if(Eta_work(k) == 0){
//       // G += 1.0;
//       if(a != b){
//         n_const_interactions+=1;
//       }else{
//         n_const_main +=1;
//       }
//     }
//    
//   }
//   
//   // add the zero interactions at very end 
//   if(n_const_interactions > 0){
//     G +=n_const_interactions;
//   }
//   
//   // add the zero interactions at very end 
//   if(n_const_main > 0){
//     M +=n_const_main;
//   }
// 
//   return G + M;
// 
// }

// This is for if we want to simulate data from the model assumption 
arma::mat get_K(int update,
                const arma::mat& X,
                const arma::mat& Eta,
                const arma::vec& lambda,
                const Rcpp::IntegerMatrix& idx,
                int eta = -1,
                int i = -1,
                int j = -1)
{
  const int N = X.n_rows;
  
  arma::mat Eta_work = Eta;   // local copy
  
  if (update == 1 && i >= 0 && j >= 0) {
    Eta_work(j, i) = Eta_work(i, j) = eta;
  }
  
  if (arma::accu(Eta_work) == 0) {
    arma::mat out(N, N, arma::fill::zeros);
    out.diag().fill(1e-8);
    return out;
  }
  
  arma::mat G(N, N, arma::fill::zeros);
  
  // we need to change a new kernel for interaction
  const int Nidx = idx.nrow();
  
  for (int k = 0; k < Nidx; ++k) {
    int i = idx(k, 0);
    int j = idx(k, 1);
    
    if(Eta_work(i,j) == 1 && i != j){
      
      // Lets use the kernel exp(D(xi,xi'))exp(D(xj,xj')) to capture the interaction
      arma::vec xj = X.col(j);
      arma::vec xj2 = arma::square(xj);
      arma::vec xi = X.col(i);
      arma::vec xi2 = arma::square(xi);

      mat D2i(N, N, arma::fill::zeros);
      mat D2j(N, N, arma::fill::zeros);

      for(int a = 0; a < N; ++a){
        for(int b = a; b < N; ++b){
          double di = xi[a] - xi[b];
          double dj = xj[a] - xj[b];

          D2i(a,b)=D2i(b,a) = di*di;
          D2j(a,b)=D2j(b,a) = dj*dj;
        }
      }

      G += interaction_kernel_1d(D2i, xi2, lambda(0)) %
        interaction_kernel_1d(D2j, xj2, lambda(0));
    }
    
  }
  
  const double inv_lambda1 = 1.0 / lambda(1);
  arma::vec eta_diag = Eta_work.diag();
  
  arma::uvec active   = arma::find(eta_diag != 0.0);
  
  arma::mat M(N, N, arma::fill::zeros);
  
  for (arma::uword k = 0; k < active.n_elem; ++k) {
    int jj = active(k);
    
    arma::vec xj = X.col(jj);
    arma::vec xj2 = arma::square(xj);

    arma::mat D2 =
      arma::repmat(xj2, 1, N) +
      arma::repmat(xj2.t(), N, 1) -
      2.0 * (xj * xj.t());

    M += eta_diag(jj) * arma::exp(-0.5 * inv_lambda1 * D2);

  }
  
  return G + M;
  
}



NysKernelPtr propose_nys_lambda(bool interaction, NysParts& current, NysParts& proposed,
    const arma::mat& X, const arma::vec& Eta, const arma::vec& lambda,
    const Rcpp::IntegerMatrix& idx, const arma::uvec& landmark_idx,
    const arma::uvec& non_landmark_idx,
    std::vector<arma::mat>& Dcross_cache, std::vector<arma::mat>& Dland_cache,
    std::vector<unsigned char>& have_cross, std::vector<unsigned char>& have_land)
{
  const int m = landmark_idx.n_elem;
  NysKernel out;
  out.C.zeros(non_landmark_idx.n_elem, m);
  out.W.zeros(m, m);
  proposed = current;
  if (arma::accu(Eta) == 0) {
    out.W.eye(m, m);
    out.W *= 1e-8;

    return std::make_shared<NysKernel>(std::move(out));
  }
  auto& unchanged = interaction ? current.M : current.G;
  if (!unchanged) unchanged = std::make_shared<NysTerms>(idx.nrow());
  proposed = current;
  auto& changed = interaction ? proposed.G : proposed.M;
  changed = std::make_shared<NysTerms>(idx.nrow());
  const double inv_lambda1 = 1.0 / lambda(1);
  // Keep the builder's interleaved addition order; cache terms only for lambda proposals.
  for (int k = 0; k < idx.nrow(); ++k) {
    if (Eta(k) != 1.0) continue;
    const int a = idx(k, 0);
    const int b = idx(k, 1);
    const bool changed_term = ((a != b) == interaction);
    auto& term = changed_term ? changed->values[k] : unchanged->values[k];
    if (!term) {
      NysKernel value;
      if (a != b) {
        const arma::mat& Dca = ensure_dsq_cross(a, X, landmark_idx, non_landmark_idx, Dcross_cache, have_cross);
        const arma::mat& Dcb = ensure_dsq_cross(b, X, landmark_idx, non_landmark_idx, Dcross_cache, have_cross);
        const arma::mat& Dla = ensure_dsq_landmark(a, X, landmark_idx, Dland_cache, have_land);
        const arma::mat& Dlb = ensure_dsq_landmark(b, X, landmark_idx, Dland_cache, have_land);
        value = interaction_kernel_blocks(a, b, X, lambda(0), landmark_idx,
          non_landmark_idx, Dca, Dcb, Dla, Dlb);
      } else {
        const arma::mat& Dc = ensure_dsq_cross(a, X, landmark_idx, non_landmark_idx, Dcross_cache, have_cross);
        const arma::mat& Dl = ensure_dsq_landmark(a, X, landmark_idx, Dland_cache, have_land);
        value.C = arma::exp(-0.5 * inv_lambda1 * Dc);
        value.W = arma::exp(-0.5 * inv_lambda1 * Dl);
      }
      term = std::make_shared<NysKernel>(std::move(value));
    }
    out.C += term->C;
    out.W += term->W;
  }

  return std::make_shared<NysKernel>(std::move(out));
}

void update_eta(int k,
                // int i,
                // int j,
                int l,
                int L,
                double sigma2,
                const arma::vec& lambdas,
                double& ll,
                const arma::vec& gammas,
                const arma::vec& betas,
                const arma::vec& constants,
                const arma::vec& Y,
                // arma::mat& Eta,
                arma::vec& Eta,
                const arma::mat& X,
                // std::vector<arma::mat>& K_cache,
                NysKernelCache& K_cache,
                NysCovarianceCache& covariance,
                std::vector<NysParts>& parts_cache,
                const Rcpp::IntegerMatrix& idx,
                // std::vector<arma::mat>& Dsq_cache,
                // std::vector<unsigned char>& have_dsq,
                const arma::uvec& landmark_idx,
                const arma::uvec& non_landmark_idx,
                std::vector<arma::mat>& Dcross_cache,
                std::vector<arma::mat>& Dland_cache,
                std::vector<unsigned char>& have_cross,
                std::vector<unsigned char>& have_land)
{
  const arma::vec lambda = lambdas.subvec(2 * l, 2 * l + 1);

  const double prob_eta = constants(0);
  const double eta_curr = Eta(k);

  const double log_lik1 = ll;
  const double log_prior1 =
    eta_curr * std::log(prob_eta) + (1.0 - eta_curr) * std::log(1.0 - prob_eta);
  const double p1 = log_prior1 + log_lik1;

  const double eta_star = 1.0 - eta_curr;

  // const arma::mat K_old = K_cache[l];
  const NysKernelPtr K_old = K_cache[l];
  // In update_eta_nys:
  NysKernel K_star;
  if (arma::accu(Eta) < 2.0) {
    K_star = get_K_nys_fast(
      1,
      X,
      Eta,
      lambda,
      idx,
      landmark_idx,
      non_landmark_idx,
      Dcross_cache,
      Dland_cache,
      have_cross,
      have_land,
      eta_star,
      k
    );

  } else {
    K_star = *K_old;
    const int a = idx(k, 0);
    const int b = idx(k, 1);
    const double delta = eta_star - eta_curr;
    if (a == b) {
      const arma::mat& Dc = ensure_dsq_cross(
        a, X, landmark_idx, non_landmark_idx, Dcross_cache, have_cross);
      const arma::mat& Dl = ensure_dsq_landmark(
        a, X, landmark_idx, Dland_cache, have_land);
      K_star.C += delta * arma::exp((-0.5 / lambda(1)) * Dc);
      K_star.W += delta * arma::exp((-0.5 / lambda(1)) * Dl);
    } else {
      const arma::mat& Dca = ensure_dsq_cross(
        a, X, landmark_idx, non_landmark_idx, Dcross_cache, have_cross);
      const arma::mat& Dcb = ensure_dsq_cross(
        b, X, landmark_idx, non_landmark_idx, Dcross_cache, have_cross);
      const arma::mat& Dla = ensure_dsq_landmark(
        a, X, landmark_idx, Dland_cache, have_land);
      const arma::mat& Dlb = ensure_dsq_landmark(
        b, X, landmark_idx, Dland_cache, have_land);
      const NysKernel G = interaction_kernel_blocks(
        a, b, X, lambda(0), landmark_idx, non_landmark_idx, Dca, Dcb, Dla, Dlb);
      K_star.C += delta * G.C;
      K_star.W += delta * G.W;
    }
  }

  K_star.factor.reset();
  K_cache[l] = std::make_shared<NysKernel>(std::move(K_star));
  
  const double log_lik2 = gammas(l) == 0.0 ? covariance.current_likelihood(Y.n_elem, sigma2) :
    cal_lik_nys(gammas, betas, Y, K_cache,landmark_idx,non_landmark_idx, L, sigma2, &covariance);
  
  const double log_prior2 =
    eta_star * std::log(prob_eta) + (1.0 - eta_star) * std::log(1.0 - prob_eta);
  const double p2 = log_lik2 + log_prior2;

  const double m = std::max(p1, p2);
  const double w1 = std::exp(p1 - m);
  const double w2 = std::exp(p2 - m);

  double prob_one;
  if (eta_curr == 1.0) {
    prob_one = w1 / (w1 + w2);
    } else {
    prob_one = w2 / (w1 + w2);
  }
    
  const double eta_new = (arma::randu() < prob_one) ? 1.0 : 0.0;

  if (eta_new != eta_curr) {
    // if Eta is a matrix
    // Eta(i, j) = eta_new;
    // Eta(j, i) = eta_new;
    
    // but for memory issue, we want to only store vector of eta
    Eta(k) = eta_new;
    if (idx(k, 0) == idx(k, 1)) parts_cache[l].M.reset();
    else parts_cache[l].G.reset();
    covariance.accept();
    ll = log_lik2;
    // keep K_cache[l] = K_star
    } else {
    K_cache[l] = K_old;  // revert
    covariance.reject();
  }
}

double prior_beta(const vec& constants, 
                  double gamma, 
                  double beta,
                  double pseudo_mean,
                  double pseudo_sd)
{
  if (gamma == 1.0) {
    const double tau2 = constants(2);
    return -0.5*std::log(tau2) - 0.5*(beta*beta)/tau2;
  }
  const double z = (beta - pseudo_mean) / pseudo_sd;
  return -std::log(pseudo_sd) - 0.5*z*z;
}

void update_beta(double& ll, 
                 double sigma2, 
                 int L, 
                 int l, 
                 double& num_accept, 
                 const vec& gammas, 
                 vec& betas,
                 const vec& Y, 
                 const vec& constants,
                 const vec& cov_beta,
                 const vec& beta_pseudo_mean,
                 const vec& beta_pseudo_sd,
                 // const std::vector<arma::mat>& K_cache
                 const NysKernelCache& K_cache,
                NysCovarianceCache& covariance,
                 const arma::uvec& landmark_idx,
                 const arma::uvec& non_landmark_idx) {
  if (gammas(l) == 0.0) {
    betas(l) = beta_pseudo_mean(l) + beta_pseudo_sd(l) * randn();
    num_accept++;
    return;
  }

  
  const double prop_var_slab = std::exp(cov_beta(l));
  const double beta = betas(l); 
  const int gamma = gammas(l);
  
  const double beta_star = beta + prop_var_slab * randn();
  
  const double prior_star = prior_beta(constants, gamma, beta_star, beta_pseudo_mean(l), beta_pseudo_sd(l));
  const double prior_curr = prior_beta(constants, gamma, beta, beta_pseudo_mean(l), beta_pseudo_sd(l));
  
  vec betas_star = betas;
  betas_star(l) = beta_star;
  
  // const double ll_star = cal_lik(gammas, betas_star, Y, constants, K_cache, L, sigma2);
  const double ll_star = cal_lik_nys(gammas, betas_star, Y, K_cache, landmark_idx,non_landmark_idx, L, sigma2, &covariance);
  
  const double log_acc = (prior_star - prior_curr) + (ll_star - ll);
  
  if (std::log(randu()) < log_acc) {
    ll = ll_star;
    betas = betas_star;
    num_accept++;
    covariance.accept();
  } else {
    covariance.reject();
  }
}

void update_gamma(int l,
                  int L,
                  double sigma2,
                  double& ll,
                  arma::vec& gammas,
                  const arma::vec& betas,
                  const arma::vec& Y,
                  const arma::vec& constants,
                  const arma::vec& beta_pseudo_mean,
                  const arma::vec& beta_pseudo_sd,
                  // const std::vector<arma::mat>& K_cache
                    const NysKernelCache& K_cache,
                NysCovarianceCache& covariance,
                    const arma::uvec& landmark_idx,
                    const arma::uvec& non_landmark_idx)
{
  const double prob_gamma = constants(1);
  const double gamma_curr = gammas(l);
  const double beta_l = betas(l);
  
  // current state
  const double log_lik1 = ll;
  const double log_prior1 = prior_beta(constants, gamma_curr, beta_l, beta_pseudo_mean(l), beta_pseudo_sd(l));
  const double p1 =
    log_lik1 + log_prior1 +
    ((1.0 - gamma_curr) * std::log(1.0 - prob_gamma) +
    gamma_curr * std::log(prob_gamma));
  
  // flipped state: temporarily flip gamma in-place
  const double gamma_star = 1.0 - gamma_curr;
  gammas(l) = gamma_star;

  // const double log_lik2 = cal_lik(gammas, betas, Y, constants, K_cache, L, sigma2);
  const double log_lik2 = cal_lik_nys(gammas, betas, Y, K_cache,landmark_idx,non_landmark_idx, L, sigma2, &covariance);
  
  const double log_prior2 = prior_beta(constants, gamma_star, beta_l, beta_pseudo_mean(l), beta_pseudo_sd(l));
  const double p2 =
    log_lik2 + log_prior2 +
    ((1.0 - gamma_star) * std::log(1.0 - prob_gamma) +
    gamma_star * std::log(prob_gamma));
  
  // stabilized probability
  const double m = std::max(p1, p2);
  const double w1 = std::exp(p1 - m);
  const double w2 = std::exp(p2 - m);
  const double prob_flip = w2 / (w1 + w2);

  const bool do_flip = (arma::randu() < prob_flip);

  if (do_flip) {
    covariance.accept();
    ll = log_lik2;   // keep flipped gamma already stored in gammas(l)
  } else{
    gammas(l) = gamma_curr;  // revert
    covariance.reject();
  }
}

rowvec mat_to_vec(mat C)
{
  int n = C.n_cols;
  rowvec X(n * n);
  
  for (int i = 0; i < n; i++)
  {
    for (int j = 0; j < n; j++)
    {
      X(i * n + j) = C(i, j); // Using your specific indexing logic
    }
  }
  return X;
}

arma::vec expand_prior_lambda(const arma::vec& prior_lambda, int L)
{
  if (prior_lambda.n_elem != 2 && prior_lambda.n_elem != 2 * L) {
    Rcpp::stop("prior_lambda must have length 2 (mu_G, mu_M) or 2*L (mu_G1, mu_M1, mu_G2, mu_M2, ...).");
  }
  if (!prior_lambda.is_finite()) {
    Rcpp::stop("All prior_lambda means must be finite.");
  }
  if (prior_lambda.n_elem == 2) {
    arma::vec means(2 * L);
    for (int l = 0; l < L; ++l) {
      means(2 * l) = prior_lambda(0);
      means(2 * l + 1) = prior_lambda(1);
    }
    return means;
  }
  return prior_lambda;
}

inline double log_prior_lambda(double log_lambda, double mean)
{
  return -0.5 * std::pow(log_lambda - mean, 2) / 0.25;
}

void update_lambda(vec& lambdas, 
                   double sigma2, 
                   double& ll, 
                   const vec& Y, 
                   const vec& prior_lambda,
                   const vec& gammas,
                   const vec& betas,
                   const mat& X, 
                   // const mat& Eta_l, 
                   const vec& Eta_l,
                   // std::vector<arma::mat>& K_cache, 
                   NysKernelCache& K_cache,
                NysCovarianceCache& covariance,
                std::vector<NysParts>& parts_cache,
                   int L, 
                   int l, 
                   const vec& proposal_sds,
                   vec& accept_lambdas,
                   const Rcpp::IntegerMatrix& idx,
                   // std::vector<arma::mat>& Dsq_cache,
                   // std::vector<unsigned char>& have_dsq,
                   const arma::uvec& landmark_idx,
                   const arma::uvec& non_landmark_idx,
                   std::vector<arma::mat>& Dcross_cache,
                   std::vector<arma::mat>& Dland_cache,
                   std::vector<unsigned char>& have_cross,
                   std::vector<unsigned char>& have_land
                   )
{
  const double proposal_sd0 = proposal_sds[2 * l];
  const double proposal_sd1 = proposal_sds[2 * l + 1];
  
  double lambda0 = lambdas[2 * l];
  double lambda1 = lambdas[2 * l + 1];

  arma::vec lambda_star(2);

  // ----- update interaction lambda -----
  double log_lambda_curr = std::log(lambda0);
  double log_lambda_prop = log_lambda_curr + std::exp(proposal_sd0) * randn();

  lambda_star[0] = std::exp(log_lambda_prop);
  lambda_star[1] = lambda1;

  // const arma::mat K_old = K_cache[l];
  const NysKernelPtr K_old = K_cache[l];
  NysParts parts_star0;
  const NysKernelPtr K_star0 = propose_nys_lambda(true,
    parts_cache[l], parts_star0, X, Eta_l, lambda_star, idx,
    landmark_idx, non_landmark_idx, Dcross_cache, Dland_cache, have_cross, have_land);
  
  K_cache[l] = K_star0;
  double ll_star = gammas(l) == 0.0 ? covariance.current_likelihood(Y.n_elem, sigma2) :
    cal_lik_nys(gammas, betas, Y, K_cache,landmark_idx,non_landmark_idx, L, sigma2, &covariance);
  
  double logprior_curr = log_prior_lambda(log_lambda_curr, prior_lambda(2 * l));
  double logprior_star = log_prior_lambda(log_lambda_prop, prior_lambda(2 * l));
  double log_acc = (ll_star - ll) + (logprior_star - logprior_curr);

  if (std::log(randu()) < log_acc) {
    lambdas[2 * l] = lambda_star[0];
    ll = ll_star;
    accept_lambdas[2 * l] += 1.0;
    lambda0 = lambdas[2 * l];
    parts_cache[l] = std::move(parts_star0);
    covariance.accept();
    // keep K_cache[l] = K_star0
    } else {
    K_cache[l] = K_old;
    covariance.reject();
  }
 
  // ----- update main-effect lambda -----
  log_lambda_curr = std::log(lambda1);
  log_lambda_prop = log_lambda_curr + std::exp(proposal_sd1) * randn();

  lambda_star[0] = lambda0;
  lambda_star[1] = std::exp(log_lambda_prop);

  // const arma::mat K_old2 = K_cache[l];
  const NysKernelPtr K_old2 = K_cache[l];
  NysParts parts_star1;
  const NysKernelPtr K_star1 = propose_nys_lambda(false,
    parts_cache[l], parts_star1, X, Eta_l, lambda_star, idx,
    landmark_idx, non_landmark_idx, Dcross_cache, Dland_cache, have_cross, have_land);
  
  K_cache[l] = K_star1;
  ll_star = gammas(l) == 0.0 ? covariance.current_likelihood(Y.n_elem, sigma2) :
    cal_lik_nys(gammas, betas, Y, K_cache,landmark_idx,non_landmark_idx, L, sigma2, &covariance);
  
  logprior_curr = log_prior_lambda(log_lambda_curr, prior_lambda(2 * l + 1));
  logprior_star = log_prior_lambda(log_lambda_prop, prior_lambda(2 * l + 1));
  log_acc = (ll_star - ll) + (logprior_star - logprior_curr);

  if (std::log(randu()) < log_acc) {
    lambdas[2 * l + 1] = lambda_star[1];
    ll = ll_star;
    accept_lambdas[2 * l + 1] += 1.0;
    parts_cache[l] = std::move(parts_star1);
    covariance.accept();
    // keep K_cache[l] = K_star1
    } else {
    K_cache[l] = K_old2;
    covariance.reject();
  }
}

double prior_sigma(vec constants,double sigma2){
  // prior for sigma
  double log_prior = constants(3)*log(constants(4))-lgamma(constants(3))-(constants(3) + 1.0)*log(sigma2)-constants(4) / sigma2;
  return log_prior;
}

// here we will need to change sigma2, ll, and accept_sigma2
// with & means we are referencing
// const mean these are read only
void update_variance(double& sigma2, 
                     const vec& Y, 
                     const vec& constants,
                     const vec& gammas,
                     const vec& betas,
                     // const std::vector<arma::mat>& K_cache, 
                     const NysKernelCache& K_cache,
                     NysCovarianceCache& covariance,
                     const arma::uvec& landmark_idx,
                     const arma::uvec& non_landmark_idx,
                     int L, 
                     double& ll, 
                     double proposal_sd,
                     int& accept_sigma2
                     ) {
  
  double log_sigma2_curr = std::log(sigma2);
  double log_sigma2_prop = log_sigma2_curr + exp(proposal_sd)*randn();
  double sigma2_star = exp(log_sigma2_prop);
  
  // double ll_star = cal_lik(gammas,betas,Y,constants,K_cache,L,sigma2_star);
  double ll_star = cal_lik_nys(gammas,betas,Y,K_cache,landmark_idx,non_landmark_idx,L,sigma2_star, &covariance, true);
  
  double logprior_curr = prior_sigma(constants,sigma2);
  double logprior_star = prior_sigma(constants,sigma2_star);
  double log_jacobian = log_sigma2_prop - log_sigma2_curr;
  
  double log_acc = (ll_star - ll) + (logprior_star - logprior_curr) + log_jacobian;
  
  if (log(randu()) < log_acc) {
    ll = ll_star;
    sigma2 = sigma2_star;
    accept_sigma2++;
    covariance.accept();
  } else {
    covariance.reject();
  }
}

IntegerMatrix extract_edges_fast(const arma::mat& A) {
  
  arma::uword p = A.n_rows;
  
  // // upper triangle (exclude diagonal)
  // arma::uvec lin_idx = arma::find( arma::trimatu(A, 1) > 0 );
  
  // upper triangle (including diagonal)
  arma::uvec lin_idx = arma::find( arma::trimatu(A, 0) > 0 );
  
  // int n_edges = (int)lin_idx.n_elem + (int)p;
  int n_edges = (int)lin_idx.n_elem;
  IntegerMatrix out(n_edges, 2);
  std::vector<bool> seen(p, false);
  
  // Off-diagonal edges
  for (arma::uword k = 0; k < lin_idx.n_elem; ++k) {
    arma::uword lin = lin_idx(k);
    
    arma::uword r = lin % p;   // row
    arma::uword c = lin / p;   // col
    
    out((int)k, 0) = (int)r;   // 0-based
    out((int)k, 1) = (int)c;   // 0-based
    
    if (!seen[r]) {
      seen[r] = true;
    }
    if (!seen[c]) {
      seen[c] = true;
    }
    
  }
  return out;
  // int diag_count = 0;
  // // Diagonal (self-loops)
  // for (arma::uword i = 0; i < p; ++i) {
  //   if(seen[i]){
  //     int row = (int)lin_idx.n_elem + diag_count;
  //     out(row, 0) = (int)i;
  //     out(row, 1) = (int)i;
  //     diag_count += 1;
  //   }
  // }
  // 
  // int n_final = (int)lin_idx.n_elem + diag_count;
  // 
  // // Trim to final size
  // IntegerMatrix res(n_final, 2);
  // for (int i = 0; i < n_final; ++i) {
  //   res(i, 0) = out(i, 0);
  //   res(i, 1) = out(i, 1);
  // }
  // 
  // return res;
}


vec extract_eta(const IntegerMatrix& idx,
                       const mat& Eta) {
  
  const int Nidx = idx.nrow();
  vec Eta_sub(Nidx, fill::zeros);
  
  for (int k = 0; k < Nidx; ++k) {
    int i = idx(k, 0);
    int j = idx(k, 1);
    Eta_sub(k) = Eta(i,j);
  }
  
  return Eta_sub;
}


Rcpp::List run_mcmc_opt_core(int iterations, int burn, int L,
                        const Rcpp::List& As,
                        const arma::vec& Y,
                        const arma::mat& X,
                        const Rcpp::List& inits,
                        const arma::vec& prior_lambda,
                        const arma::mat& X_cov,
                        const Rcpp::IntegerVector& landmark_idx_R,
                        const arma::vec& beta_pseudo_mean,
                        const arma::vec& beta_pseudo_sd,
                        bool pilot, bool fix_gammas = false)
{
  const int n = Y.n_elem;
  const int p = X.n_cols;
  
  arma::vec constants = inits[0];
  double sigma2 = inits[1];
  arma::vec lambdas = inits[2];
  arma::vec betas = inits[3];
  arma::vec gammas = inits[4];
  Rcpp::List Etas_in = inits[5];
  if (pilot || fix_gammas) gammas.ones();
  const bool has_covariates = X_cov.n_elem > 0;
  arma::vec beta_cov(X_cov.n_cols, arma::fill::zeros);
  arma::vec residual;
  if (has_covariates) residual = Y;
  const arma::vec& response = has_covariates ? residual : Y;
  arma::uvec landmark_idx = Rcpp::as<arma::uvec>(landmark_idx_R);
  landmark_idx -= 1;  // convert R 1-based indices to C++ 0-based
  
  arma::uvec mark(n, arma::fill::zeros);
  for (arma::uword ii = 0; ii < landmark_idx.n_elem; ++ii) {
    mark[landmark_idx[ii]] = 1;
  }
  
  arma::uvec nonland_idx = arma::find(mark == 0);

  // setup memory storage for distance matrix
  std::vector<mat> Dsq_cache(p);
  // a integer data type store small, non-negative whole numbers; create P vector with value 0;
  // this has less memory than int 
  std::vector<unsigned char> have_dsq(p, 0);

  // here we need to change list into C++ vectors 
  std::vector<arma::mat> A_cache(L);
  NysKernelCache K_cache(L);
  std::vector<NysParts> parts_cache(L);
  NysCovarianceCache covariance(L);
  std::vector<arma::mat> Dcross_cache(p);
  std::vector<arma::mat> Dland_cache(p);
  std::vector<unsigned char> have_cross(p, 0);
  std::vector<unsigned char> have_land(p, 0);
  
  
  std::vector<arma::vec> Eta_cache(L);
  std::vector<Rcpp::IntegerMatrix> idx_cache(L);
  std::vector<arma::mat> eta_store(L);
  
  // we are creating each matrix inside the vector
  for (int l = 0; l < L; ++l) {
    A_cache[l] = Rcpp::as<arma::mat>(As[l]);
    // Eta_cache[l] = Rcpp::as<arma::mat>(Etas_in[l]) % A_cache[l];
    
    idx_cache[l] = extract_edges_fast(A_cache[l]);
    Eta_cache[l] = extract_eta(idx_cache[l] ,Rcpp::as<arma::mat>(Etas_in[l]) % A_cache[l]);

    K_cache[l] = std::make_shared<NysKernel>(get_K_nys_fast(
      0, X, Eta_cache[l],
      lambdas.subvec(2*l, 2*l + 1),
      idx_cache[l],
      landmark_idx,
      nonland_idx,
      Dcross_cache,
      Dland_cache,
      have_cross,
      have_land
    ));
    // eta_store[l].set_size(iterations, p * p);
    if (!pilot) {
      eta_store[l].set_size(iterations, idx_cache[l].nrow());
      eta_store[l].fill(arma::datum::nan);
    }
  }

  arma::mat beta_save(L, iterations);
  arma::mat beta_cov_save;
  if (!pilot && has_covariates) beta_cov_save.set_size(X_cov.n_cols, iterations);
  arma::mat gamma_save, lambda_save;
  arma::vec sigma_save, ll_save;
  if (!pilot) {
    gamma_save.set_size(L, iterations);
    lambda_save.set_size(2 * L, iterations);
    sigma_save.set_size(iterations);
    ll_save.set_size(iterations);
  }
  
  int accept_sigma2 = 0;
  int total_sigma2 = 0;
  double proposal_sig = -1.0;
  arma::vec accept_beta(L, arma::fill::zeros);
  arma::vec total_accept(L, arma::fill::zeros);
  arma::vec cov_beta(L, arma::fill::value(-1.0));
  arma::vec proposal_sd(2 * L, arma::fill::value(-1.0));
  arma::vec accept_lambda(2 * L, arma::fill::zeros);
  arma::vec total_accept_lambda(2 * L, arma::fill::zeros);

  double ll = cal_lik_nys(gammas, betas, response, K_cache,landmark_idx,nonland_idx, L, sigma2, &covariance);
  covariance.accept();
  
  ProgressBar(0, iterations, 100);
  for (int iteration = 1; iteration <= iterations; ++iteration) {
    if (has_covariates) {
      update_beta_cov(beta_cov, residual, ll, Y, X_cov, sigma2, covariance);
    }




    for (int l = 0; l < L; ++l) {
      // arma::mat& Eta = Eta_cache[l];
      arma::vec& Eta = Eta_cache[l];

      Rcpp::IntegerMatrix& idx = idx_cache[l];

      update_beta(ll, sigma2, L, l, accept_beta[l], gammas, betas, response, constants, cov_beta, beta_pseudo_mean, beta_pseudo_sd, K_cache, covariance, landmark_idx,nonland_idx);

      if (!pilot && !fix_gammas) {
      update_gamma(l, L, sigma2, ll, gammas, betas, response, constants, beta_pseudo_mean, beta_pseudo_sd, K_cache, covariance, landmark_idx,nonland_idx);
      }

      const int Nidx = idx.nrow();
      for (int k = 0; k < Nidx; ++k) {
        update_eta(k, l, L, sigma2, lambdas, ll, gammas, betas,
                   constants, response, Eta, X, K_cache, covariance, parts_cache, idx,
                   landmark_idx,
                   nonland_idx,
                   Dcross_cache,
                   Dland_cache,
                   have_cross,
                   have_land);
      }

      update_lambda(lambdas, sigma2, ll, response, prior_lambda, gammas, betas,
                    X, Eta, K_cache, covariance, parts_cache, L, l, proposal_sd, accept_lambda,
                    idx,landmark_idx,nonland_idx,
                    Dcross_cache,
                    Dland_cache,
                    have_cross,
                    have_land);


      // eta_store[l].row(iteration - 1) = mat_to_vec(Eta);
      if (!pilot) eta_store[l].row(iteration - 1) = Eta.t();

      if (iteration % 100 == 0) {
        if (iteration <= burn) {
          proposal_sd[2*l] += (accept_lambda[2*l] / 100.0 > 0.4) ? 0.1 : -0.1;
          proposal_sd[2*l + 1] += (accept_lambda[2*l + 1] / 100.0 > 0.4) ? 0.1 : -0.1;
          cov_beta[l] += (accept_beta[l] / 100.0 > 0.4) ? 0.1 : -0.1;
        } else {
          total_accept_lambda[2*l] += accept_lambda[2*l];
          total_accept_lambda[2*l + 1] += accept_lambda[2*l + 1];
          total_accept[l] += accept_beta[l];
        }
        accept_lambda[2*l] = 0;
        accept_lambda[2*l + 1] = 0;
        accept_beta[l] = 0;
      }
    }

    update_variance(sigma2, response, constants, gammas, betas, K_cache, covariance,landmark_idx,nonland_idx, L, ll, proposal_sig, accept_sigma2);

    if (iteration % 100 == 0) {
      double accept_100 = accept_sigma2;
      if (iteration <= burn) {
        proposal_sig += (accept_100 / 100.0 > 0.4) ? 0.1 : -0.1;
      } else {
        total_sigma2 += accept_sigma2;
      }
      accept_sigma2 = 0;
    }

    beta_save.col(iteration - 1) = betas;
    if (!pilot) {
    if (has_covariates) beta_cov_save.col(iteration - 1) = beta_cov;
    gamma_save.col(iteration - 1) = gammas;
    lambda_save.col(iteration - 1) = lambdas;
    sigma_save(iteration - 1) = sigma2;
    ll_save(iteration - 1) = ll;
    }
    ProgressBar(iteration, iterations, 100);
    // Rcpp::List post_Y = cal_post(gammas, betas, sigma2, K_cache, L, Y);
    // Y_whole.col(iteration - 1) = Rcpp::as<arma::vec>(post_Y["Y"]);
  }

  if (pilot) return Rcpp::List::create(Rcpp::_["beta_save"] = beta_save.t());

  // For output purpose, we want to change the format of Eta to a list
  Rcpp::List eta_whole_out(L);
  Rcpp::List idx_out(L);

  for (int l = 0; l < L; ++l){
    eta_whole_out[l] = eta_store[l];
    idx_out[l] = idx_cache[l] + 1;
  }

  Rcpp::List result = Rcpp::List::create(
    Rcpp::_["gamma_save"] = gamma_save.t(),
    Rcpp::_["beta_save"] = beta_save.t(),
    Rcpp::_["sigma_save"] = sigma_save,
    Rcpp::_["eta_whole"] = eta_whole_out,
    Rcpp::_["eta_idx"] = idx_out,
    Rcpp::_["lambda_save"] = lambda_save.t(),
    Rcpp::_["ll_save"] = ll_save // ,
    // Rcpp::_["Y"] = Y_whole.t()
  );
  if (has_covariates) result["beta_cov_save"] = beta_cov_save.t();
  return result;
}


} // namespace bpsmkl_nystrom

// [[Rcpp::export]]
Rcpp::List run_mcmc_opt(int iterations, int burn, int L,
                    const Rcpp::List& As,
                    const arma::vec& Y,
                    const arma::mat& X,
                    const Rcpp::List& inits,
                    const Rcpp::IntegerVector& landmark_idx_R,
                    int pilot_iterations,
                    Rcpp::Nullable<Rcpp::IntegerVector> pilot_burn = R_NilValue,
                    const Rcpp::NumericVector& prior_lambda = Rcpp::NumericVector::create(0.6931471805599453, 0.0),
                    Rcpp::Nullable<Rcpp::NumericMatrix> X_cov = R_NilValue,
                    bool pseudo_mcmc = true)
{
  using namespace bpsmkl_nystrom;

  if (iterations <= 0 || burn < 0 || burn > iterations) {
    Rcpp::stop("Require iterations > 0 and 0 <= burn <= iterations.");
  }
  if (pseudo_mcmc && pilot_iterations < 0) {
    Rcpp::stop("pilot_iterations must be nonnegative.");
  }
  const int pilot_burn_count = !pseudo_mcmc ? 0 : pilot_burn.isNull()
    ? pilot_iterations / 2 : Rcpp::as<int>(pilot_burn.get());
  if (pseudo_mcmc && pilot_iterations > 0 &&
      (pilot_iterations < 2 || pilot_burn_count < 0 || pilot_burn_count > pilot_iterations - 2)) {
    Rcpp::stop("The beta pilot must retain at least two draws after pilot_burn.");
  }
  if (L <= 0 || As.size() != L || inits.size() < 6) {
    Rcpp::stop("Require L > 0, L pathway matrices in As, and six initial-value entries.");
  }
  const arma::vec constants = Rcpp::as<arma::vec>(inits[0]);
  const arma::vec initial_lambdas = Rcpp::as<arma::vec>(inits[2]);
  const arma::vec initial_betas = Rcpp::as<arma::vec>(inits[3]);
  const arma::vec initial_gammas = Rcpp::as<arma::vec>(inits[4]);
  const Rcpp::List initial_etas = inits[5];
  if (constants.n_elem != 5) {
    Rcpp::stop("constants must contain exactly five entries: p_eta, p_gamma, active beta variance, sigma2 prior shape, sigma2 prior scale.");
  }
  if (!std::isfinite(constants(2)) || constants(2) <= 0.0) {
    Rcpp::stop("The active beta prior variance constants(2) must be finite and positive.");
  }
  if (initial_lambdas.n_elem != 2 * L || initial_betas.n_elem != L ||
      initial_gammas.n_elem != L || initial_etas.size() != L) {
    Rcpp::stop("Initial lambdas, betas, gammas, and etas must match the pathway count L.");
  }

  if (X.n_rows != Y.n_elem || Y.n_elem == 0 || landmark_idx_R.size() == 0) {
    Rcpp::stop("Require nonempty matching X/Y and at least one landmark.");
  }
  std::vector<unsigned char> seen_landmarks(Y.n_elem, 0);
  for (int index : landmark_idx_R) {
    if (index == NA_INTEGER || index < 1 || index > static_cast<int>(Y.n_elem)) {
      Rcpp::stop("Landmark indices must be valid R observation indices.");
    }
    if (seen_landmarks[index - 1]) Rcpp::stop("Landmark indices must be unique.");
    seen_landmarks[index - 1] = 1;
  }

  arma::mat covariates(Y.n_elem, 0);
  if (X_cov.isNotNull()) {
    covariates = Rcpp::as<arma::mat>(X_cov.get());
    if (covariates.n_elem == 0) {
      covariates.set_size(Y.n_elem, 0);
    } else {
      if (covariates.n_rows != Y.n_elem) {
        Rcpp::stop("X_cov must have one row per response observation.");
      }
      if (!covariates.is_finite()) {
        Rcpp::stop("X_cov must contain only finite values.");
      }
      if (covariates.n_cols > covariates.n_rows || arma::rank(covariates) != covariates.n_cols) {
        Rcpp::stop("X_cov must have full column rank for the flat beta_cov prior.");
      }
    }
  }

  const arma::vec lambda_prior_mean = expand_prior_lambda(
    Rcpp::as<arma::vec>(prior_lambda), L);
  const arma::vec pilot_mean(L, arma::fill::zeros);
  const arma::vec pilot_sd(L, arma::fill::ones);
  if (!pseudo_mcmc) {
    Rcpp::Rcout << "Starting main MCMC with N(0,1) beta pseudo-priors...\n";
    Rcpp::List result = run_mcmc_opt_core(
      iterations, burn, L, As, Y, X, inits, lambda_prior_mean, covariates, landmark_idx_R,
      pilot_mean, pilot_sd, false);
    return result;
  }
  if (pilot_iterations == 0) {
    Rcpp::List fixed_inits = Rcpp::clone(inits);
    Rcpp::Rcout << "Starting feature-selection MCMC with all gammas fixed at 1...\n";
    Rcpp::List result = run_mcmc_opt_core(
      iterations, burn, L, As, Y, X, fixed_inits, lambda_prior_mean, covariates, landmark_idx_R,
      pilot_mean, pilot_sd, false, true);
    result["beta_pseudo_mean"] = arma::vec();
    result["beta_pseudo_sd"] = arma::vec();
    result["beta_pilot_save"] = arma::mat(0, L);
    return result;
  }

  Rcpp::List pilot_inits = Rcpp::clone(inits);
  Rcpp::Rcout << "Sampling beta pseudo-priors with all gammas fixed at 1...\n";
  const Rcpp::List pilot_fit = run_mcmc_opt_core(
    pilot_iterations, pilot_burn_count, L, As, Y, X, pilot_inits, lambda_prior_mean, covariates, landmark_idx_R,
    pilot_mean, pilot_sd, true);
  const arma::mat beta_pilot_save = Rcpp::as<arma::mat>(pilot_fit["beta_save"]);
  const arma::mat retained_betas = arma::abs(beta_pilot_save.rows(pilot_burn_count, pilot_iterations - 1));
  const arma::vec beta_pseudo_mean = arma::mean(retained_betas, 0).t();
  const arma::vec beta_pseudo_sd = 1.5 * arma::stddev(retained_betas, 0, 0).t();
  for (int l = 0; l < L; ++l) {
    if (!std::isfinite(beta_pseudo_mean(l)) || !std::isfinite(beta_pseudo_sd(l)) ||
        beta_pseudo_sd(l) <= 0.0) {
      Rcpp::stop("Invalid beta pseudo-prior moments for pathway %d; increase the pilot length or check its mixing.", l + 1);
    }
  }

  Rcpp::Rcout << "Starting main MCMC with fixed beta pseudo-priors...\n";
  Rcpp::List result = run_mcmc_opt_core(
    iterations, burn, L, As, Y, X, inits, lambda_prior_mean, covariates, landmark_idx_R,
    beta_pseudo_mean, beta_pseudo_sd, false);
  result["beta_pseudo_mean"] = beta_pseudo_mean;
  result["beta_pseudo_sd"] = beta_pseudo_sd;
  result["beta_pilot_save"] = beta_pilot_save;
  return result;
}
