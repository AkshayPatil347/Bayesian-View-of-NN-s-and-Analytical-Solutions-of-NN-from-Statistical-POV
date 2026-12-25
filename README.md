# Bayesian-View-of-NN-s-and-Analytical-Solutions-of-NN-from-Statistical-POV

This is the code implementation of the research 

'Bayesian View of Neural Networks and Statistical Point of View to Representation Learning.'
September 2026
DOI: 10.13140/RG.2.2.19820.12166
LicenseCC BY 4.0
Akshay Patil

https://www.researchgate.net/publication/414266817_Bayesian_View_of_Neural_Networks_and_Statistical_Point_of_View_to_Representation_Learning


Batch Norm and Layer Norm for Higher Order Momnets itself can act as Lagrangian activation function Strategy in deep NN
(Some approaches here , work on par with feedforward NN)
Batch Norm -> Leads to NonParametric Setup where the weights increase with number of classifiers , and Layer Norm -> Leads to Parametric kind
of setup where the weights depends on the dimensions d and not number of datapoints , both should perform the same theoritically , but better
to go for Layer Norm to save compute ...
Now only convolution Patches / shared and sparse classical linearized Layer needs to be added to increase accuracy ,

# Batch Norm Implementation ->
Comparing with the Research "Bayesian View of NN and Analytical Solution of FFNN from Statistical POV" , there
are few changes here , for saving compute the paramters are shared for moments for same features if x is same 
i.e. alpha is dependent immediately on its multiplication scalar term in the moment ... 
and hence for test one can directly get the alpha from the table depending on the corresponding x_value 
also Here we are still using gradient descent , but for this to be truly analytical solution we should have taken N moments
i.e. N equations for N unknowns of weights for d features i.e. N x d weights and this is nonparametric way , we again have to
find the test datapoints weights for new test datapoints each , as given in the research (theoritical)
But this provides a practical implementation as a proof that this method of representation learning from statistical
point of view works i.e. the learnt representation has mean zero , variance 1 , and all the higher order moments zero
TO increase the accuracy further , either the moment loss regularization weight can be reduced or other constraints , hyperparameter
tuning , or changing the hypothesis equation in this statiscal setting can be researched...
can be thought of , but at least by observed overfitting on train data we can say that this architechture has enough capacity to overfit ,
Now to improve the classification accuracy better hyperparameter tuning like num of bins or regularization or parameter sharing with sparsity
can be thought of...

# Bayesian View of NN's and Analytical Solutions of NN's from Statistical POV -> research implementation
This is not the demonstration of Analytical Solution but it is demonstration that this method works
and hence N equations (from N order moments ) and N unknowns (Linear weights no binning) can yield analytical solution with good working accuracy
and this method of representation learning stems purely from just statistics (higher order moments)...

# Batch Norm with Making the Higher Order Moments zero , and Using Lagragian Multipliers with get mapped alpha strategy Experiments ->

Experiment 1 ->
Epoch: 5 / 500 Train Loss :0.01348516 Train Accuracy : 0.5717 Val Accuracy : 0.3571 on second momnet matching class

Experiment 2 ->
num_bins = 256 , num_grids = 4096 , num_moments = 256
Epoch: 43 / 500 Train Loss :0.01527069 Train Accuracy : 0.4725 Val Accuracy : 0.3235 Classification_Loss:0.0153 mom_loss : 0.00656871596675046

Experiment 3 ->
num_bins = 1024 , num_grids = 4096 , num_moments = 500
Epoch: 101 / 500 Train Loss :0.01425171 Train Accuracy : 0.5114 Val Accuracy : 0.3133 Classification_Loss:0.0143 mom_loss : 0.0021923243753008137

Experiment 4 ->
num_moments: int = 10000,num_bins: int = 10000,num_grid: int = 1024,  # Resolution of the 1D x -> z lookup grid
Epoch: 101 / 500 Train Loss :0.01425171 Train Accuracy : 0.5114 Val Accuracy : 0.3133 Classification_Loss:0.0143 mom_loss : 0.0021923243753008137

# Layer Norm Implementation does not have Lagrangian Multipliers but trainable weights per feature per moment i.e. Parametric Style to save compute

This Layer Norm that also makes the higher order moments zero to learn a new represention can also be thought as a Lagrangian Activation Function Strategy ,
and can be extended in deep learning setup as well , also various different strategies/recipes in these are implemented...

For a single layer on can get analytical solution of the representation from Statistical POV , we have 3072 x Number of Moment Unknowns , make it equal to the number of equations
obtained from number of datapoints to get the analytical solutions , for this case of CIFAR 10 , 1 layer we have 3072 unknowns per moment of feature , and we have 60000 datapoints , so
we can take 60000//3072 number of moments to get the analytical solution of the weights per feature and do this for all feature with 60000//3072 number of moments , in style of Interpolation in Vander Monde... ofcourse one can also increase the number of moments in which case by minimizing the MSE try to get the pseudo inverse solution...
but here I use the good old gradient descent...

LayerMomentMatchingNetwork ->
Epoch: 5 / 500 Train Loss :0.02232372 Train Accuracy : 0.5094 Val Accuracy : 0.4219 Classification_Loss:0.0223 mom_loss : 6.887509691776657e-06 Later Overfits...

LayerMomentMatchingNetworkNormalizedWeights ->
Epoch: 7 / 500 Train Loss :0.02692399 Train Accuracy : 0.4708 Val Accuracy : 0.4048 Classification_Loss:0.0269 mom_loss : 0.001331915501970409


PerChannelMomentMatchingNetworkCase1 ->
Epoch: 40 / 500 Train Loss :0.02458556 Train Accuracy : 0.4838 Val Accuracy : 0.3845 Classification_Loss:0.0246 mom_loss : 0.004199023239417263

DeepClassConditionalMoment Matching (On Par with FFNN) and the Hyperparameter setting can further be changed... (Here the Moment Matching layer acts as an activation function to get the new representation)
Hyperparameter Setting 1 -> Num_channels -> 3 , Moments -> 50,20,10 , Num_layers -> 3 , Layer Width -> 1024,256,64
Epoch: 8 / 500 Train Loss :0.01399393 Train Accuracy : 0.7040 Val Accuracy : 0.4841 Classification_Loss:0.0140 mom_loss : 0.0768845569853637

DeepPerChannelMomentMatchingNetwork ->
Epoch: 14 / 500 Train Loss :0.00596395 Train Accuracy : 0.8693 Val Accuracy : 0.4644 Classification_Loss:0.0060 mom_loss : 0.0265921097026427

StackedPerChannelMomentMatchingNetwork
Epoch: 4 / 500 Train Loss :0.01721574 Train Accuracy : 0.6239 Val Accuracy : 0.4335 Classification_Loss:0.0172 mom_loss : 0.005151412488346926

ClassConditionalMomentMatchingNetwork
Epoch: 6 / 500 Train Loss :0.03213061 Train Accuracy : 0.4290 Val Accuracy : 0.3546 Classification_Loss:0.0321 mom_loss : 0.0010370450975283093
