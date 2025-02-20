"""
Gaussian Mixture Likelihood Model with Heteroskedastic Option & Kl Constraints to Standard Gaussian
-----------------
Modified from "Darts" package
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.distributions.kl import kl_divergence
from torch.distributions import Normal as _Normal

class GaussianMixtureLikelihood():
    def __init__(
            self, offset, sigma_factor=1.0, prior_strength=1.0, beta_nll=0.5):
        """
        This class is designed for the characteristic of whole-building energy comsumption at each hour, since the energy components can be divided int two parts:        - Gaussian Mixture Model (GMM) of occupant-driven loads, since occupancy level is a categorical variable. This type of load is linearly mapped from the occupancy level variable, therefore, we use a GMM to represent
        - We call the rest part which may still follow normal distribution, the input variable can be other calendar variables, weather (especially outdoor air temperature, or daylight), depends on the system setup. We should further divide into a modelled part driven by other external variables ("ext") and the final residual part ("res") tat we wnat it to be close to a standard normal defined by the prior.
        
        Then the summation of this two component still follows a GMM distribution, we adapt aunivariate normal distribution from the "DARTS" package, as shown below:
        
        Univariate Gaussian distribution.

        https://en.wikipedia.org/wiki/Normal_distribution

        Instead of the pure negative log likelihood (NLL) loss, the loss function used
        is the :math:`\\beta`-NLL loss [1]_, parameterized by ``beta_nll`` in (0, 1).
        For ``beta_nll=0`` it is equivalent to NLL, however larger values of ``beta_nll`` can
        mitigate issues with NLL causing effective under-sampling of poorly fit regions
        during training. ``beta_nll=1`` provides the same gradient for the mean as the MSE loss.

        - Univariate continuous distribution.
        - Support: :math:`\\mathbb{R}`.
        - Parameters: mean :math:`\\mu \\in \\mathbb{R}`, standard deviation :math:`\\sigma > 0`.

        Parameters
        ----------
        prior_sigma
            for the prior mean, we assume it always 0, the standard deviation is given dynamically afterwards, we only consider if we need a factor and how much is it. (default: 1)
        prior_strength
            strength of the loss regularisation induced by the prior
        beta_nll
            The parameter :math:`0 \\leq \\beta \\leq 1` of the :math:`\\beta`-NLL loss [1]_.
            Default: 0. (equivalent to NLL)

        References
        ----------
        .. [1] Seitzer et al.,
               "On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks"
               https://arxiv.org/abs/2203.09168
        """
        self.prior_mu = 0.0
        self.offset = offset # We hope to let the temp-driven module learn the actual temp-driven load, which means aan additional offset mean/scale has been minused, we should add it back
        self.sigma_factor = sigma_factor
        self.min_sigma = 1e-6  # Minimum allowable value for sigma
        self.beta_nll = beta_nll
        self.normal_nllloss = nn.GaussianNLLLoss(
            reduction="none" if self.beta_nll > 0.0 else "mean", full=True
        )
        self.softplus = nn.Softplus()
        self.prior_strength = prior_strength
    
    def gmm_nllloss(self, occu_probs, occu_mu,occu_sigma, base_mu, ext_mu, res_mu, res_sigma, target, prior_sigma):
        """
        occu_mu (num_channels): installed capacity of occupant-driven energy systems at each occupancy level, standing for a series of given mean value for the GMM model with "num_channels" components
        occu_sigma (num_channels): similarly, the given standard deviation of the capacity at each occupancy rate, i.e., given variance for the GMM model with "num_channels" components
        
        base_mu (bs, num_steps, 1): A batch & sequence of the possible constant base load during unoccupied hours
        ext_mu (bs, num_steps, 1): A batch & sequence of the weather or calender-driven loads that will be added to the mean value of "res" component of the total energy consumption, i.e., mean value of the normal distributions as "res"
        
        res_mu (bs, num_steps, 1): A batch & sequence of the mean value for "res" component of the total energy consumption, i.e., mean value of the normal distributions as "res"
        res_sigma (bs, num_steps, 1) or None: If it's given, it should be a batch & sequence of the given standard deviation for  "res" component of the total energy consumption, i.e., standard deviation value of the normal distributions as "res". Otherwise, it means we do not assume the variance 
        
        target (bs, num_steps, 1): the ground truth batch & sequence of the whole building energy consumption
        """
        # 1. calculate total mean and sigma:
        if occu_mu.dim() == 4:
            base_mu = base_mu.unsqueeze(1).unsqueeze(2).unsqueeze(3) # 别忘了改如果base和prior_sigma改成动态的！Changed when correcting loss!!
            base_mu = base_mu.expand(-1, occu_mu.size(1), 1, occu_mu.size(3))
            
            #combined_mu = ext_mu + base_mu + res_mu # (bs, num_steps, 1, (optional: num_samples))
            combined_mu = base_mu # + res_mu # (bs, num_steps, 1, (optional: num_samples))
            combined_mu = combined_mu.expand(-1, -1, occu_mu.size(2), -1)  # (bs, num_steps, num_channels, (optional: num_samples))
            target = target.unsqueeze(2)
            target_expanded = target.expand(-1, -1, occu_mu.size(2), -1)* occu_probs  # (bs, num_steps, num_channels, (optional: num_samples))
        else:
            base_mu = base_mu.unsqueeze(1).unsqueeze(2) # 别忘了改如果base改成动态的！
            base_mu = base_mu.expand(-1, occu_mu.size(1), 1)
            
            #combined_mu = ext_mu + base_mu + res_mu # (bs, num_steps, 1, (optional: num_samples))
            combined_mu = base_mu # + res_mu # (bs, num_steps, 1, (optional: num_samples))
            combined_mu = combined_mu.expand(-1, -1, occu_mu.size(2))  # (bs, num_steps, num_channels)
            target_expanded = target.expand(-1, -1, occu_mu.size(2))* occu_probs  # (bs, num_steps, num_channels)
        
        total_mean = combined_mu + occu_mu + ext_mu # (bs, num_steps, num_channels)
        occu_var = occu_sigma ** 2  # (num_channels)
        if res_sigma is not None:
            res_var = res_sigma.contiguous() ** 2  # (bs, num_steps, 1)
        else:
            res_var = prior_sigma ** 2  # Use prior as a minimal homo-var for residual
            
        if occu_mu.dim() == 4:
            combined_var = res_var.expand(-1, -1, occu_var.size(2), -1)  # (bs, num_steps, num_channels, (optional: num_samples))
        else:
            combined_var = res_var.expand(-1, -1, occu_var.size(2))  # (bs, num_steps, num_channels)
            
        total_var = combined_var + occu_var  # (bs, num_steps, num_channels)
            
        # 2. apply tne NLL loss of the normal distribution for each of te normal componenet of "GMM" specified by "total_mean" and "total_var")
        loss = self.normal_nllloss(total_mean, target_expanded, total_var)

        # 3. further apply Beta-NLL to account for the heteroskedastic issue as mentioned before for each of the normal componenet of "GMM"
        if self.beta_nll > 0.0:
            loss = loss * (total_var.detach() ** self.beta_nll)

        weighted_loss = loss * occu_probs # from this line changed to correct loss form
      
        return weighted_loss.sum(dim=2) # Sum over channels

    def compute_loss(self,occu_probs, occu_mu, occu_sigma, base_mu, ext_mu, res_mu, res_sigma, target, prior_sigma, use_prior=False):
        """
        Computes total loss that further combines the Kl loss defined on the residual part of prediction. For the prior, we always assume it has zeo mean and 
        """
        loss = self.gmm_nllloss(occu_probs, occu_mu, occu_sigma, base_mu, ext_mu, res_mu, res_sigma,target, prior_sigma)
    
        if use_prior:
            device = occu_mu.device
            if occu_mu.dim() == 4:
                prior_sigma = prior_sigma.unsqueeze(1).unsqueeze(2).unsqueeze(3) # 别忘了改如果base和prior_sigma改成动态的！
                prior_sigma = prior_sigma.expand(-1, occu_mu.size(1), 1, occu_mu.size(3))
        
            else:
                prior_sigma = prior_sigma.unsqueeze(1).unsqueeze(2) # 别忘了改如果base和prior_sigma改成动态的！
                prior_sigma = prior_sigma.expand(-1, occu_mu.size(1), 1)
            
            prior_sigma_scaled = prior_sigma * self.sigma_factor  # Scale the input prior sigma

            prior_distr = self._distr_from_params((self.prior_mu, prior_sigma_scaled))
            
            res_sigma = torch.clamp(res_sigma, min=self.min_sigma)
            out_distr = self._distr_from_params((res_mu, res_sigma))
    
            # Loss regularization using the prior distribution
            kl_loss = kl_divergence(prior_distr, out_distr).squeeze(2)

            loss += self.prior_strength*kl_loss
            
        if occu_mu.dim() == 4:
            return loss
        else:
            return loss.mean()

    @property
    def _prior_params(self):
        return self.prior_mu, self.prior_sigma

    def _distr_from_params(self, params):
        mu, sigma = params
        return _Normal(mu, sigma)
    
"""
    @property
    def num_parameters(self) -> int:
        return 2
    def sample(self, model_output: torch.Tensor) -> torch.Tensor:
        mu, sigma = self._params_from_output(model_output)
        return torch.normal(mu, sigma)
"""