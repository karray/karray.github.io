---
layout: post
title: "Your Classifier Has Always Been a Multiple-Instance Learner"
description: "Why standard image classifiers already recognise multiple objects in space, how certain head designs break that signal, and what comes for free once you read before pooling."
styles:
  - /assets/css/gap-mil.css
tags: XAI, Image Classification, Multiple-Instance Learning, CAM, CNN, ViT
---

We keep treating standard image classifiers as single-output models, leaving their built-in spatial capabilities untapped. Bypassing global average pooling in a pretrained classifier turns a single global prediction into a map of local class scores for free. Anyone working with vision models can use this spatial map right away to audit model failures and examine how networks handle unlabelled background. This post shows why the maths works and how to extract these maps from convolutional networks and vision transformers, revealing their differences under the hood.

<!--more-->

Step outside with a camera and snap a photo of a dog in a park or a coffee cup on a café table. Real-world images almost never isolate a single subject against a blank studio wall. Large parts of every frame consist of background, often alongside other objects. Standard image classifiers are nevertheless built to return just one class for the entire scene. That single-label design exists for practical reasons, as annotating data for dedicated object detectors is expensive. Assigning one label per image is far cheaper than manually outlining every item across thousands of pictures, allowing researchers to scale datasets into the millions.

Even when trained with a single label per image, a vision network does not process the scene as one undifferentiated block. Whether an architecture relies on convolutional layers or transformer blocks, it transforms an input image into a coarse spatial feature grid. Each cell in that grid holds a vector of numbers representing what the network has detected in the corresponding region of the scene. In an earlier post on [label-free feature attribution]({% post_url 2026-10-01-unsupervised-feature-attribution %}), we averaged each cell across its feature channels to reveal where prominent features respond without using any class labels.

{% include heatmap-grid.html id="fig-lafam" data=site.data.lafam_results class="wide" %}

To see how those spatial features turn into a category label, it helps to view a vision classifier as a feature encoder and a linear classification head. A typical encoder transforms a $224 \times 224$ image into a $7 \times 7$ grid of $C$-dimensional feature vectors. The linear head expects a single $C$-dimensional vector and maps it to $K$ class scores called logits, and the highest-scoring category becomes the final image-level prediction. To bridge these two stages, most modern classifiers place global average pooling (GAP) in between, averaging each channel across all 49 cells to collapse the grid into a single embedding.

<details markdown="1">
<summary>Why GAP is a default pooling in modern models</summary>
Early deep convolutional networks, such as AlexNet and VGG, converted spatial grids into predictions by flattening the entire feature tensor into one long vector and feeding it into parameter-heavy fully connected layers. With millions of weights tied to specific grid coordinates, a classification head had to learn the same object-to-feature associations independently for every location and could easily memorise training pictures instead of learning general visual concepts. Keeping those networks from overfitting forced engineers to rely heavily on aggressive regularisation such as dropout. Flattening also locked models to a fixed spatial layout, breaking whenever an input image arrived at a different resolution.

GAP [<a href="#lin2014network" data-ref="lin2014network">Lin et al.</a>] addresses these limitations by eliminating learnable parameters at the transition to the classification head. Averaging each feature channel across the grid converts a spatial map of local responses into a single score measuring how strongly a visual pattern appears across the scene. If a channel responds to fur texture or bicycle spokes, its spatial mean captures the overall presence of that feature no matter where the subject appears in the frame. Without a downstream dense layer to recombine scattered signals, individual channels are forced to encode meaningful semantic concepts directly. Computing a mean over whatever grid dimensions the encoder outputs also frees the network from a fixed input resolution while building translation invariance into the representation. The trade-off is that GAP discards relative spatial geometry, treating the picture as an unordered collection of local detections. That geometric blind spot is harmless when assigning a single category label to an image, yet it makes GAP poorly suited for robotics and embodied agents that need exact coordinates to grasp objects or navigate around obstacles.
</details>

{% include posts/gap-mil-pipeline.html id="fig-pipeline" wide=true model="resnet50:ResNet-50" item="pets_indoors" caption="How a GAP classifier answers. The encoder turns the picture into a 7 × 7 grid of feature vectors with 2048 channels each (six of the 2048 feature maps are shown). GAP averages each map into a single number, and the linear head turns this pooled vector into 1000 class scores. Flip the switch to bypass GAP. The head then scores every cell on its own, and the single answer splits into a dense readout: in front each cell's top class, behind it the score maps of the image's next classes." %}


Combining spatial averaging with a linear classifier gives us a useful mathematical property. In ordinary arithmetic, averaging a list of numbers and multiplying by a weight gives the exact same result as multiplying each number by that weight first and averaging afterwards. Adding a constant bias behaves the same way. Since GAP is an average and a linear head is a weighted sum plus a bias, the two operations can be swapped. Once a model is trained, we can skip pooling altogether and apply the trained classification head directly to every cell in the feature grid. Applying the classifier pointwise replaces the single global output with a $7 \times 7$ map of local class scores known as a dense readout. Taking the spatial average of those local scores recovers the original image-level logits exactly.

<details markdown="1">
<summary>Math behind it</summary>

Consider a model $M = f \circ \text{GAP} \circ E$, where $E$ is an encoder and $f$ is a linear classification head. Given an input image $x$, the encoder produces a spatial feature tensor $F = E(x) \in \mathbb{R}^{C \times H \times W}$, where $C$ is the number of feature channels and $(H, W)$ are the grid dimensions. Flattening this grid gives $N = H \times W$ cells corresponding to distinct patches in $x$, with each cell holding a $C$-dimensional feature vector $h_i \in \mathbb{R}^C$ for $i = 1, \dots, N$. The pooling operator collapses these $N$ vectors into a single mean vector $\bar{h} = \text{GAP}(F) = \frac{1}{N} \sum_{i=1}^{N} h_i$.

For any target category $c$, a linear classification head $f_c(h) = w_c^\top h + b_c$ uses a learned weight vector $w_c \in \mathbb{R}^C$ and scalar bias $b_c \in \mathbb{R}$ to compute the global logit $z_c$. Since multiplication and addition distribute across summation, we can bypass $\text{GAP}$ and move the linear head inside the average.

$$
z_c = \underbrace{w_c^\top \left( \frac{1}{N} \sum_{i=1}^{N} h_i \right) + b_c}_{f_c(\bar{h})}
    = \frac{1}{N} \sum_{i=1}^{N} \underbrace{\left( w_c^\top h_i + b_c \right)}_{f_c(h_i) = Z_{c,i}}
$$

Applying the trained head $f$ independently to each cell's feature vector $h_i$ yields the local logit $Z_{c,i}$ for class $c$ at grid cell $i$. Reshaping these scores across all $K$ categories back onto the $H \times W$ grid produces the dense readout $Z \in \mathbb{R}^{K \times H \times W}$, whose spatial average equals the global logit vector $z$. Taking $\arg\max_c Z_{c,i}$ at each cell then converts those continuous local scores into a grid of top-1 patch predictions.

</details>

{% include posts/gap-mil-readout.html wide=true id="fig-readout" variant="readout" items="pets_indoors:Pets indoors;six_objects:Six objects;two_dogs:Two dogs;dog_and_cat:Dog and cat;bus_and_taxi:Bus and taxi;doughnuts_newspaper:Doughnuts;spider_web:Spider web" caption="Dense readout. Each cell shows the class its own score ranks first. Pick a class in either list to see its score in every cell; their average is the image score. Hover or tap cells to read their top five." %}

You can try it yourself in a [live demo]({{ '/demos/lafam/?mode=imagenet_classes' | relative_url }}), on the examples, your own pictures or your camera, with nothing leaving your device.

That equivalence reveals how standard classifiers learn from complex scenes. During training, the network implicitly scores every cell across the spatial grid, yet the dataset provides only a single image-level label for the whole input. In machine learning, training on an unlabelled collection of items with a single class label is known as multiple-instance learning (MIL). Each image acts as a bag, and its grid cells serve as individual instances that remain unlabelled throughout training. Treating those cells as strictly independent instances is only a working approximation, as overlapping convolutional receptive fields and transformer self-attention share context across neighbouring regions. Even so, the linear equivalence holds exactly, meaning every GAP classifier with a linear head already functions as a mean-aggregation MIL model.

<details  markdown="1">
<summary>Where does multiple-instance learning come from?</summary>
Researchers originally formulated MIL in the late 1990s for drug discovery, where screening tests indicate whether a candidate molecule is active without revealing which of its possible three-dimensional conformations caused the reaction [<a href="#dietterich1997solving" data-ref="dietterich1997solving">Dietterich et al.</a>, <a href="#maron1998a" data-ref="maron1998a">Maron and Lozano-Pérez</a>]. In this setup, the candidate molecule acts as a bag, and each individual shape it can adopt counts as an instance inside that bag. Training labels apply only to the bag as a whole while the individual instances remain unlabelled.

The framework later became essential in digital pathology, where gigapixel tissue slides are far too large for GPU memory to process in a single pass and signs of disease often hide in a tiny fraction of the slide. Marking every tumour cell by hand is impractical at scale, yet clinical archives already pair each slide with a single patient diagnosis. Slicing the scan into small tiles lets a model process the slide piece by piece as a bag of unlabelled tissue patches [<a href="#shao2021transmil" data-ref="shao2021transmil">Shao et al.</a>].
</details>

## Built-in diagnostics

Treating a GAP classifier as a mean-aggregation MIL model explains why models may fail on multi-object scenes. On *Six objects* in {% include fig-ref.html id="fig-readout" %}, every model outputs a single global label even though its dense readout reveals all six subjects across the grid. Standard top-1 evaluation counts any other valid object in the frame as an error. A common alternative is top-5 accuracy, but it is a poor workaround because its five guesses cannot even cover all six subjects in that image. Moreover, a ranked list of global scores never shows whether predictions come from distinct objects or surrounding context. Adding multi-label annotations, as in ReaL [<a href="#beyer2020are" data-ref="beyer2020are">Beyer et al.</a>], is expensive and still leaves the spatial evidence hidden. On ImageNet, ResNet-50 achieves 80.3% top-1 accuracy, yet when GAP is bypassed it predicts the labelled class in at least one cell inside the object's bounding box on 94.3% of images, with similar rates across all evaluated GAP models [<a href="#karjauv2026rethinking" data-ref="karjauv2026rethinking">Karjauv</a>].

Averaging across the grid does more than hide secondary objects. A plain spatial average gives every cell equal weight, so strong local evidence over a small subject can be diluted by larger objects or surrounding textures. On *Pets indoors* in {% include fig-ref.html id="fig-readout" %}, most models output *sliding door* globally, ranking both animal categories far lower. The dense readouts again reveal the cat and dog in their respective grid cells. Generating a standard CAM heatmap [Zhou et al.] for the top prediction highlights only *sliding door* evidence, leaving other objects hidden unless each class is queried in advance. Applying the full linear head across every category generalises CAM into an all-class readout, exposing competing predictions across the grid in a single forward pass.

The same dilution appears at scale on ImageNet-A [<a href="#hendrycks2021natural" data-ref="hendrycks2021natural">Hendrycks et al.</a>], a benchmark of natural images collected specifically because they fool ImageNet classifiers. On this dataset, ResNet-50 reaches only 7.2% top-1 accuracy, but when GAP is bypassed it still predicts the true class in at least one grid cell on 38.9% of those images. In many of those errors, visual perception worked fine while mean aggregation lost the vote.

### Isolating shortcuts and correlations

Shortcut learning is another well-documented challenge in which a classifier relies on co-occurring context [<a href="#geirhos2020shortcut" data-ref="geirhos2020shortcut">Geirhos et al.</a>]. In ImageNet *tench* images, an angler typically holds the fish, making the surrounding fingers a strong local cue for that class [<a href="#brendel2019approximating" data-ref="brendel2019approximating">Brendel and Bethge</a>]. In *bearskin* images, models also predict *bearskin* across cells covering the military uniform below the fur hat. Under single-label supervision, this behaviour follows directly from dataset statistics. A red tunic accompanies the *bearskin* label almost as consistently as the hat itself, giving the network no training signal to separate them.

Standard evaluations detect this reliance through image-level accuracy drops on modified benchmarks, while single-class heatmaps show only where one chosen label activates. Evaluating all classes on the spatial grid at once separates regions supplying evidence for the target label from regions supporting competing categories and reveals which classes take over when the target object is removed.

Combining dense readouts with object removal measures how far these correlations extend across the grid. {% include fig-ref.html id="fig-shortcuts" %} shows that after the foreground object is cleanly removed, all tested models still output *tench* and *bearskin* as their top global prediction and keep *dumbbell* among their top four predictions. The dense readouts isolate the source of the shortcuts.

{% include posts/gap-mil-readout.html id="fig-shortcuts" variant="pair" wide=true labels="Object present|Object removed" items="tench|tench_removed:Tench;bearskin|bearskin_removed:Bearskin;dumbbell|dumbbell_removed:Dumbbell" caption="The object removed. The tench and the bearskin keep most of their votes without the fish or the hat; the dumbbell, a control, loses them. Hover a cell to compare the same position in both pictures, or pick a class to see its scores." %}

### Tracing adversarial attacks

Adversarial attacks add tiny pixel perturbations to alter the global output of a classifier without visibly altering an image [<a href="#madry2018towards" data-ref="madry2018towards">Madry et al.</a>]. A targeted projected gradient descent (PGD) attack computes pixel updates from the gradient of the image-level loss. Under GAP, each global class logit equals the unweighted mean across all grid locations, so the final prediction switches as soon as the spatial average for the target class overtakes the original class.

Standard evaluations typically check whether that single global label changes. Bypassing GAP exposes how those updates change local predictions across the spatial grid, as shown in {% include fig-ref.html id="fig-attack" %}. Across twenty PGD steps on *Dog and cat*, the perturbation shifts the global prediction from *German shepherd* towards *sombrero*. The perturbation does not affect every location uniformly. Specific cells switch to *sombrero* across iterations, and the image-level label can flip when only a small fraction of the cells assign their top score to that class. Most remaining locations may still retain their initial top prediction while local logit shifts raise the spatial mean for *sombrero* above *German shepherd*.

{% include posts/gap-mil-readout.html id="fig-attack" variant="attack" wide=true items="dog_and_cat_pgd:Dog and cat" caption="A targeted attack towards <em>sombrero</em>, twenty steps of projected gradient descent. Drag along the strip of small grids to move through the steps; red marks cells voting <em>sombrero</em>." %}


## Classifiers are implicit MIL

Every diagnostic example so far examines pretrained models at inference time. A sceptical reader might note that algebra alone does not explain why local logits align with real objects. The linear equivalence guarantees only that local scores average to the global logit. Nothing in that identity prevents a network from outputting nearly uniform predictions across the grid, or noisy local scores that happen to cancel out in the mean.

Standard training appears to work against spatial separation as well. Under this mean-aggregation MIL formulation, cross-entropy loss acts only on the single image-level logit vector, and backpropagation through GAP sends the exact same gradient to every spatial cell before pooling. On a single bag, that uniform gradient carries no information about which instances contain the labelled object and which cover background or competing subjects. That ambiguity is the central credit-assignment problem of multiple-instance learning. Across a full dataset, however, instances recombine across different bags. Target-class features co-occur consistently with the matching label, while unlabelled neighbours vary across images and appear under their own labels elsewhere. Over repeated updates, local features separate by category without any spatial supervision, provided two categories do not always appear together.

{% include fig-ref.html id="fig-live" %} puts this MIL training dynamic to a direct test in the browser. Each generated $5 \times 5$ grid acts as a bag of 25 spatial instances containing several geometric shapes drawn from ten classes. During training, one visible shape is sampled uniformly at random as the sole bag label, leaving the remaining shapes unlabelled. That constraint imposes a strict ceiling on image-level accuracy. When a bag contains $n$ distinct classes, even an ideal classifier cannot predict which visible label was selected, capping expected top-1 accuracy at $1/n$. Global accuracy therefore stays low even after the model reaches the theoretical limit. In the dense readout before pooling, the network still classifies each occupied cell accurately as training progresses, purely from one random bag label per image.

<details markdown="1">
<summary>Gradient flow and recombination under GAP</summary>
Using the same notation as above, softmax converts the global logits $z_c$ into class probabilities $p_c$, and cross-entropy loss against a single label $y$ gives $\mathcal{L}(z, y) = -\log p_y$. Define $y_c = 1$ when $c = y$ and $0$ otherwise, so the gradient with respect to each global logit is $\frac{\partial \mathcal{L}}{\partial z_c} = p_c - y_c$.

Differentiating through GAP shows that every feature vector $h_i$ on the final spatial grid receives the exact same gradient.

$$\frac{\partial \mathcal{L}}{\partial h_i} = \frac{1}{N} \sum_{c=1}^{K} (p_c - y_c) w_c$$

The cell index $i$ does not appear on the right-hand side. That spatial uniformity holds only at the final feature grid before pooling and ends once gradients enter the learnable parameters. In the linear head, the gradient for each class weight vector $w_c$ averages the local feature vectors $h_i$ scaled by the class error $p_c - y_c$.

$$\frac{\partial \mathcal{L}}{\partial w_c} = \frac{1}{N} \sum_{i=1}^{N} (p_c - y_c) h_i$$

Deeper inside the encoder $E$, the uniform pre-pooling gradient propagates backwards through local activations that vary across grid locations, producing distinct parameter updates for distinct visual patterns.

A concrete example quantifies the recombination asymmetry. Suppose a grid contains $n = 3$ distinct shapes sampled without replacement from $K = 10$ classes, with one visible shape chosen uniformly at random as $y$. Given that class $c$ appears in the grid, $y = c$ occurs with probability $1/3$. Any specific other class $c' \neq c$ shares that grid with probability $2/9$ and becomes the label in one-third of those cases, giving a probability of $2/27$.

In standard vision architectures, the vectors $h_i$ are not strictly independent instances. Overlapping receptive fields in CNNs and self-attention in ViTs mix context across spatial locations. That spatial mixing couples both the forward feature vectors $h_i$ and the gradients flowing back through $E$.
</details>

{% include posts/gap-mil-live.html id="fig-live" caption="A toy SynMIL that trains in your browser. Press Train. The model learns from one label per picture. On the right, a picture it has never seen: every cell shows the shape its own scores name. Shape cells turn teal when that is the shape they hold and red when it is not, stronger when surer. Empty cells still have to name one of the ten shapes, and their answer is shown in grey. Hover or tap a cell for its six highest scores." %}

## CNNs vs. ViTs

Spatial feature vectors are never completely independent. Convolutional neural networks (CNNs) and vision transformers (ViTs) aggregate spatial context across an image in fundamentally different ways. In a CNN, each spatial feature aggregates visual input from a local region of the image called its receptive field. Receptive fields expand with network depth, so a final feature vector covers a wider area than its own grid cell. Even so, its effective receptive field remains tightly localised around the centre of that cell [<a href="#luo2016understanding" data-ref="luo2016understanding">Luo et al.</a>]. Each convolutional feature vector therefore responds mainly to visual patterns inside or directly adjacent to its own cell.

A vision transformer divides an image into patches and encodes each patch as a feature vector called a token. Self-attention allows every token to exchange information with every other token within a single layer, and some attention heads already aggregate global context across the entire frame early in the network [<a href="#raghu2021do" data-ref="raghu2021do">Raghu et al.</a>]. Even architectures that restrict full global attention distribute spatial context quickly. Swin-B shifts local attention windows across successive blocks, while MaxViT-B combines local windows with a sparse global grid. In both designs, context propagates across the whole image within a few layers.

{% include fig-ref.html id="fig-recap" %} below from a post on [LRP]({% post_url 2026-10-31-why-lrp-fails-quietly %}) demonstrates it. You can hover over the grid output on the left to see how the relevance for each individual feature vector flows back to the pixels.

{% include posts/label-free-lrp-stack.html id="fig-recap" model="resnet50" %}

That architectural split changes what the linear head predicts from individual spatial features. In a CNN, narrow local context often leaves a feature vector over an ambiguous object part with too little evidence to identify the whole object. Across almost every example in {% include fig-ref.html id="fig-readout" %}, isolated foreground features yield incorrect or closely related labels. In transformer-based models, self-attention distributes dominant class evidence across the token grid, so nearly every spatial feature scores highest for the same label even over empty background. One plausible explanation comes down to local signal strength. Feature vectors over plain background have low norms and weak visual evidence, as seen in the earlier post on label-free feature attribution, so global attention dominates their representations. Feature vectors over a distinct foreground object encode stronger local evidence and preserve their own class predictions, while self-attention propagates that evidence to ambiguous parts such as animal legs or fur. {% include fig-ref.html id="fig-occlusion" %} shows this contrast directly. Before occlusion, the evaluated transformer-based models predict the ground-truth class across the entire grid, yet the target label disappears from every spatial feature once the object is occluded.

{% include posts/gap-mil-readout.html id="fig-occlusion" variant="pair" wide=true names="off" labels="Original|Occluded" image="off" items="elephant|elephant_occluded:Elephant;goldfinch|goldfinch_occluded:Goldfinch;snail|snail_occluded:Snail" caption="Three pictures with every cell under the object greyed out, as in the paper’s occlusion protocol, read at the final layer. Hover a cell to compare both pictures, or pick a class to see its scores." %}

Results across the ImageNet validation set confirm how sharply the two families diverge. On unmodified images, Swin-B and MaxViT-B predict the ground-truth class in at least one background cell on 89.2% and 90.3% of images [<a href="#karjauv2026rethinking" data-ref="karjauv2026rethinking">Karjauv</a>]. The evaluated CNNs sit much lower at 34.5% to 55.3%. Once the foreground box is masked out, Swin-B and MaxViT-B drop to 35.8% and 37.9%, close to the occluded CNN range of 24.6% to 34.7%. Most background target predictions in these transformers vanish the moment the object is hidden. They carry propagated foreground context far more often than standalone shortcuts.

Residual connections make it possible to inspect that propagation across network depth in {% include fig-ref.html id="fig-layers" %}. Applying the final linear head to intermediate block outputs reveals what class evidence has formed at each layer, though only the final block yields an exact decomposition of the image-level logits. ViT-M/16 GAP pools its patch tokens directly without a `[CLS]` token, allowing inspection across all twelve blocks. For Swin-B and ConvNeXt-B, intermediate spatial features from the final two stages pass through the remaining downsampling layers before the linear head scores them.

{% include posts/gap-mil-readout.html id="fig-layers" variant="pair" wide=true names="off" image="off" labels="Original|Edited" models="vitm:ViT-M/16 GAP;swin:Swin-B;convnext:ConvNeXt-B" items="elephant_layers|elephant_occluded_layers:Elephant;goldfinch_layers|goldfinch_occluded_layers:Goldfinch;snail_layers|snail_occluded_layers:Snail;tench_layers|tench_removed_layers:Fish;dog_and_cat_layers|dog_and_cat_adv_layers:Attack" caption="Where the evidence for a class appears and how it spreads, read after each block with the final classifier. Each picture is shown next to an edited copy: the elephant, the goldfinch and the snail greyed out, the fish inpainted away, and the dog and cat after twenty steps of an attack towards <em>sombrero</em>, made against each model itself. Drag along the strip to move through the blocks. Red marks cells voting for the picture's class. ViT-M/16 GAP is read after each of its twelve blocks on its 14 × 14 token grid, Swin-B and ConvNeXt-B after the blocks of their last two stages, through their own downsampling." %}

The layer-by-layer readouts separate foreground context propagation from shortcuts and adversarial attacks. In the elephant scene, elephant evidence appears over the animal in late blocks and then spreads across the bare walls and floor. Once the animal is greyed out, not a single feature vector scores highest for elephant at any depth, showing that those background predictions originate from the visible subject. In the fish scene, inpainting the tench away does not eliminate the label. Predictions for tench still emerge over the angler and the pond before spreading across the grid, exposing a learned contextual shortcut. Under twenty PGD steps towards sombrero, target predictions appear on a handful of feature vectors in middle blocks and expand outwards. In ViT-M/16 GAP and to a lesser extent ConvNeXt-B, sombrero replaces predictions across the low-evidence background while the feature vectors over the dog and cat retain their original class evidence.

## The elephant in the room

It is time to talk about the elephant in the room, and not only the one in {% include fig-ref.html id="fig-occlusion" %}. Throughout this post, I have stepped around an obvious problem. Look back at any dense readout, at the carpet under the pets, the sky around the goldfinch or the bare walls around the elephant. Every one of those cells names some object.

Standard classifiers have no background or abstain option inside their thousand-class head, which means every single empty patch of sky, carpet, or grass is forced to cast a vote for *some* foreground object class. ImageNet even has an *African elephant* class, so a patch of empty floor is free to vote for one. Simply thresholding low-confidence cells does not fix this cleanly, because sweeping confidence or prototype thresholds reduces background false alarms only by sacrificing foreground localisation along with them [<a href="#karjauv2026rethinking" data-ref="karjauv2026rethinking">Karjauv</a>].

Why not simply add a background class? {% include fig-ref.html id="fig-background" %} tries it on the toy from {% include fig-ref.html id="fig-live" %}, with an eleventh output for background. A class learns only what some label asks of it. If no picture is ever labelled *background* (*Class only*), the class stays silent and the empty cells keep naming shapes. If background counts as one more thing in every picture and is sometimes the label (*As a label*), most empty cells learn it, at some cost to the shapes. Only pictures that contain nothing at all and carry the label *background* (*Empty pictures*) settle it. Every empty cell then says background, and the shapes are named as well as before. These are the negative bags of classic MIL, bags without a single positive instance.

{% include posts/gap-mil-live.html id="fig-background" mode="background" caption="The one-label toy with a background class. Pick how pictures are labelled and press Train. An empty cell is now right (teal) when it says background and wrong (red) when it names a shape. Compare <em>Class only</em> with <em>Empty pictures</em>." %}

ImageNet has no negative bags. Every image carries one of the thousand labels, so the model never sees a picture that says none of these, and a cell on grass or sky has to vote for whatever co-occurs with grass or sky. The toy also makes the fix look easier than it is. An empty cell there is pure noise, unlike any shape, while real background is grass, water and walls, which genuinely correlate with the classes. A background class trained on empty pictures would still compete with real context evidence, as the tench shows.

## Practical recommendations and what comes next

Once you recognise that a classifier with GAP and a linear head is an exact MIL model, two popular architectural habits suddenly look like self-inflicted wounds. Both leave image-level accuracy almost unchanged, yet both silently sever the exact link between local visual evidence and the final decision.

The first trap is the `[CLS]` token in Vision Transformers. When ViT was introduced [<a href="#dosovitskiy2021an" data-ref="dosovitskiy2021an">Dosovitskiy et al.</a>], the authors copied the special classification token from BERT in natural language processing, prepending an extra learnable vector to gather information from the patches so the head could read only that vector at the end. Yet in their own ablation appendix (Appendix D.3), the authors noted that an initial poor score with global average pooling had nothing to do with the `[CLS]` token or with GAP itself, and simply reflected a mismatched learning rate. Properly tuned, GAP performs just as well as `[CLS]`, while keeping every patch token inside the exact bag sum. When you apply a `[CLS]`-trained head to patch tokens as an informal probe, as with `ViT-B/16 [CLS]`, the spatial average misses the actual image logits by up to 9.47 logits across ImageNet-1K because the classifier never trained on the patches directly [<a href="#karjauv2026rethinking" data-ref="karjauv2026rethinking">Karjauv</a>].

The second trap is stacking a multi-layer perceptron (MLP) head after pooling instead of a single linear layer. Back in 2016, the original CAM paper already had to strip away AlexNet's and VGG's multi-layer fully connected heads and replace them with GAP plus a single linear projection so spatial scores could be read [<a href="#zhou2016learning" data-ref="zhou2016learning">Zhou et al.</a>]. Years later, in self-supervised learning, the SimCLR paper examined why placing a nonlinear MLP projection head after the pooled representation changed what survived at the output (Section 4.2 and Appendix B.4) [<a href="#chen2020a" data-ref="chen2020a">Chen et al.</a>]. A nonlinear MLP acts as an information bottleneck that combines pooled features nonlinearly, discarding transformation details such as colour and rotation that live cleanly before the head.

To measure that damage directly in supervised classifiers, we can train pairs of ResNet-18 and GAP ViT-S/32 models on ImageNet-1K, swapping only the final single linear layer for a three-layer MLP with ReLU activations [<a href="#karjauv2026rethinking" data-ref="karjauv2026rethinking">Karjauv</a>]. For ResNet-18, image-level top-1 accuracy nudged up slightly from 70.5% to 71.4%, looking completely healthy on a standard leaderboard. Underneath, however, foreground cell localisation collapsed from 52.8% down to 16.3%. The MLP only sees the globally pooled vector during training, so it learns to rely on nonlinear interactions between features scattered across the entire image, features that rarely coexist inside a single spatial cell before pooling. (In ViT-S/32, self-attention already mixes features across tokens before pooling, softening the drop from 49.7% to 47.4%, yet the exact bag-sum identity is still lost.)

Treating standard classifiers as the multiple-instance learners they already are changes how you design, train, and inspect vision models, without adding a single extra parameter or training loss.

- Pair GAP with a single linear head. In both CNNs and Vision Transformers, skip the `[CLS]` token and avoid nonlinear MLP heads when you want faithful spatial attribution. You keep full image-level accuracy while retaining an exact, additive decomposition over spatial instances.
- Train on pooled embeddings with cheap labels, then unpool at test time. Single-label supervision over multi-object scenes still teaches accurate local class detectors across the dataset, as SynMIL shows cleanly. Never discard spatial grids before checking what they already separate.
- Give background a way out, or read it with care. A background class learns only from negative bags, pictures that contain none of the classes. Without them, every empty cell in a dense readout still names something.
- Inspect the dense readout before blaming the encoder. Whenever a classifier fails on a cluttered image or an adversarial benchmark like ImageNet-A, compare the global winner against the local cell grid to tell perception failures apart from simple pooling dilution, shortcuts, and mask artefacts.

How CNNs keep background cells quiet by shrinking their feature vectors while Vision Transformers use attention to fill background tokens with the object's identity is the geometry we will unpack in the next post.

## References

{%- capture references -%}
Dietterich, T. G., Lathrop, R. H., & Lozano-Pérez, T. | 1997 | Solving the Multiple Instance Problem with Axis-Parallel Rectangles;
Maron, O., & Lozano-Pérez, T. | 1998 | A Framework for Multiple-Instance Learning;
Lin, M., Chen, Q., & Yan, S. | 2014 | Network In Network;
Oquab, M., Bottou, L., Laptev, I., & Sivic, J. | 2015 | Is Object Localization for Free? Weakly-Supervised Learning with Convolutional Neural Networks;
Russakovsky, O., et al. | 2015 | ImageNet Large Scale Visual Recognition Challenge;
Zhou, B., Khosla, A., Lapedriza, A., Oliva, A., & Torralba, A. | 2016 | Learning Deep Features for Discriminative Localization;
Luo, W., Li, Y., Urtasun, R., & Zemel, R. | 2016 | Understanding the Effective Receptive Field in Deep Convolutional Neural Networks;
Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. | 2018 | Towards Deep Learning Models Resistant to Adversarial Attacks;
Brendel, W., & Bethge, M. | 2019 | Approximating CNNs with Bag-of-local-Features Models Works Surprisingly Well on ImageNet;
Beyer, L., Hénaff, O. J., Kolesnikov, A., Zhai, X., & van den Oord, A. | 2020 | Are We Done with ImageNet?;
Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. | 2020 | A Simple Framework for Contrastive Learning of Visual Representations;
Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. | 2020 | Shortcut Learning in Deep Neural Networks;
Dosovitskiy, A., et al. | 2021 | An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale;
Hendrycks, D., et al. | 2021 | Natural Adversarial Examples;
Raghu, M., Unterthiner, T., Kornblith, S., Zhang, C., & Dosovitskiy, A. | 2021 | Do Vision Transformers See Like Convolutional Neural Networks?;
Shao, Z., Bian, H., Chen, Y., Wang, Y., Zhang, J., Ji, X., & Zhang, Y. | 2021 | TransMIL: Transformer Based Correlated Multiple Instance Learning for Whole Slide Image Classification;
Yun, S., Oh, S. J., Heo, B., Han, D., Choe, J., & Chun, S. | 2021 | Re-Labeling ImageNet: From Single to Multi-Labels, from Global to Localized Labels;
Jain, S., Salman, H., Wong, E., Zhang, P., Vineet, V., Vemprala, S., & Madry, A. | 2022 | Missingness Bias in Model Debugging;
Karjauv, A. | 2026 | Rethinking Global Average Pooling: Your Classifier Is Secretly a Multi-Instance Learner;
{%- endcapture -%}

{% include reference.html ref=references %}
