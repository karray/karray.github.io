---
layout: post
title: "Your Classifier Has Always Been a Multiple-Instance Learner"
date: 2026-12-23 22:19:00 +0100
description: "Why standard image classifiers already recognise multiple objects in space, how certain head designs break that signal, and what comes for free once you read before pooling."
styles:
  - /assets/css/gap-mil.css
tags: XAI, Image Classification, Multiple-Instance Learning, CAM, CNN, ViT
image:
  path: /assets/img/posts/gap-mil/preview.jpg
  width: 1200
  height: 630
  alt: A photo of a cat and a dog at a window passes through a ResNet-50 encoder, and its features branch two ways. Through GAP and the linear head they give a single prediction, sliding door. Sent straight to the linear head they give a prediction for every feature vector in a 7 by 7 grid.
---

We keep treating standard image classifiers as single-output models, leaving their built-in spatial capabilities untapped. Bypassing global average pooling in a pretrained classifier turns a single image-level prediction into a map of local class scores for free. Anyone working with vision models can use this spatial map right away to audit model failures and examine how networks handle unlabelled background. This post shows why the maths works and how to extract these maps from convolutional networks and vision transformers, revealing their differences under the hood.

<!--more-->

Step outside with a camera and snap a photo of a dog in a park or a coffee cup on a café table. Real-world images almost never isolate a single subject against a blank studio wall. Large parts of every frame consist of background, often alongside other objects. Standard image classifiers are nevertheless built to return just one class for the entire scene. That single-label design exists for practical reasons, as annotating data for dedicated object detectors is expensive. Assigning one label per image is much cheaper than manually outlining every item across thousands of images, allowing researchers to scale datasets into the millions.

Even when trained with a single label per image, a vision network does not process the scene as one undifferentiated block. Whether an architecture relies on convolutional layers or transformer blocks, it transforms an input image into a coarse spatial feature grid. Each position in that grid holds a feature vector representing what the network has detected in the corresponding region of the scene. In an earlier post on [label-free feature attribution]({% post_url 2026-10-01-unsupervised-feature-attribution %}), each feature vector was averaged across its channels to reveal where prominent features respond without using any class labels.

{% include heatmap-grid.html id="fig-lafam" data=site.data.lafam_results class="wide" opacity=80 %}

To see how those spatial features turn into a category label, it helps to view a vision classifier as a feature encoder and a linear classification head. A typical encoder transforms a $224 \times 224$ image into a $7 \times 7$ grid of $C$-dimensional feature vectors. The linear head expects a single $C$-dimensional vector and maps it to $K$ class scores called logits, and the highest-scoring category becomes the final image-level prediction. To bridge these two stages, most modern classifiers place global average pooling (GAP) in between, averaging each channel across all 49 feature vectors to collapse the grid into a single embedding.

<details markdown="1">
<summary>Why GAP?</summary>
Early deep convolutional networks, such as AlexNet and VGG, converted spatial grids into predictions by flattening the entire feature tensor into one long vector and feeding it into parameter-heavy fully connected layers. With millions of weights tied to specific grid coordinates, a classification head had to learn the same object-to-feature associations independently for every location and could easily memorise training pictures instead of learning general visual concepts. To keep the networks from overfitting, engineers relied heavily on aggressive regularisation such as dropout. A flattened vector also locked each model to one input resolution, as every weight was tied to a fixed grid position.

GAP [<a href="#lin2014network" data-ref="lin2014network">Lin et al.</a>] addresses these limitations by eliminating learnable parameters at the transition to the classification head. The average of each feature channel converts a spatial map of local responses into a single score that measures how strongly a visual pattern appears across the scene. If a channel responds to fur texture or bicycle spokes, its spatial mean captures the overall presence of that feature no matter where the subject appears in the frame. Without a downstream dense layer to recombine scattered signals across space, the feature channels must carry semantic information directly. A mean also frees the network from a fixed input resolution while building translation invariance into the representation. The trade-off is that GAP discards relative spatial geometry, treating the picture as an unordered collection of local detections. That geometric blind spot is harmless when assigning a single category label to an image, but it makes GAP poorly suited for robotics and embodied agents that need exact coordinates to grasp objects or navigate around obstacles.
</details>

{% include posts/gap-mil-pipeline.html id="fig-pipeline" wide=true model="resnet50:ResNet-50" item="pets_indoors" caption="How a GAP classifier answers. The encoder turns the picture into a 7 × 7 grid of feature vectors with 2048 channels each (six of the 2048 feature maps are shown). GAP averages each map into a single number, and the linear head turns these 2048 numbers into 1000 class scores. Flip the switch to bypass GAP. The head then scores every feature vector on its own, and the single answer splits into a dense readout: in front the top class of every position, behind it the score maps of the next-ranked image classes." %}


GAP followed by a linear classifier has a useful mathematical property. In ordinary arithmetic, averaging a list of numbers and multiplying by a weight gives the exact same result as multiplying each number by that weight first and averaging afterwards. A constant bias behaves the same way. Once a model is trained, we can skip pooling altogether and apply the classification head directly to every feature vector in the grid. Applying the classifier pointwise yields a $7 \times 7$ map of local logits known as a dense readout, as shown in {% include fig-ref.html id="fig-readout" %}. If we average these local logits, we recover the original image-level logits exactly.

<details markdown="1">
<summary>Maths behind it</summary>

Consider a model $M = f \circ \text{GAP} \circ E$, where $E$ is an encoder and $f$ is a linear classification head. Given an input image $x$, the encoder produces a spatial feature tensor $F = E(x) \in \mathbb{R}^{C \times H \times W}$, where $C$ is the number of feature channels and $(H, W)$ are the grid dimensions. The flattened grid has $N = H \times W$ spatial positions, each holding a $C$-dimensional feature vector $h_i \in \mathbb{R}^C$ for $i = 1, \dots, N$. The pooling operator collapses these $N$ vectors into a single mean vector $\bar{h} = \text{GAP}(F) = \frac{1}{N} \sum_{i=1}^{N} h_i$.

For any target category $c$, a linear classification head $f_c(h) = w_c^\top h + b_c$ uses a learned weight vector $w_c \in \mathbb{R}^C$ and scalar bias $b_c \in \mathbb{R}$ to compute the image-level logit $z_c$. Since multiplication and addition distribute across summation, we can bypass $\text{GAP}$ and move the linear head inside the average.

$$
z_c = \underbrace{w_c^\top \left( \frac{1}{N} \sum_{i=1}^{N} h_i \right) + b_c}_{f_c(\bar{h})}
    = \frac{1}{N} \sum_{i=1}^{N} \underbrace{\left( w_c^\top h_i + b_c \right)}_{f_c(h_i) = Z_{c,i}}
$$

The trained head $f$, applied independently to each feature vector $h_i$, yields the local logit $Z_{c,i}$ for class $c$ at spatial position $i$. These scores, arranged across all $K$ categories on the $H \times W$ grid, form the dense readout $Z \in \mathbb{R}^{K \times H \times W}$, whose spatial average equals the image-level logit vector $z$. An $\arg\max_c Z_{c,i}$ at each position then converts those continuous local scores into a grid of top-1 local predictions.

Some models apply a layer normalisation between pooling and the linear layer, as ConvNeXt-B does. The decomposition stays exact if every feature vector is centred on its own channel mean and divided by the standard deviation of $\bar{h}$, the same denominator for all vectors. MaxViT-B applies the same post-pooling normalisation followed by a linear projection, a tanh nonlinearity, and a second linear layer. Its dense readouts in this post use a linear approximation of the tanh around the pooled hidden vector produced by that first linear layer, under which the local logits still average exactly to the image logits.

</details>

This post compares five pretrained ImageNet classifiers that span convolutional and transformer designs, namely ResNet-50, ConvNeXt-B, Swin-B, MaxViT-B, and ViT-M/16 GAP.

{% include posts/gap-mil-readout.html wide=true id="fig-readout" variant="readout" items="pets_indoors:Pets indoors;six_objects:Six objects;two_dogs:Two dogs;dog_and_cat:Dog and cat;bus_and_taxi:Bus and taxi;tench:Tench;bearskin:Bearskin;dumbbell:Dumbbell;elephant:Elephant;goldfinch:Goldfinch;snail:Snail" caption="Dense readout. Each cell shows the class with the highest score from the linear head for its feature vector. Pick a class in either list to see its score at every cell. Their average is the image score. Hover or tap cells to read their top five." %}

You can try it yourself in a [live demo]({{ '/demos/lafam/?mode=imagenet_classes' | relative_url }}), or reproduce the figures and experiments in the [companion notebook](https://github.com/karray/deep-unboxing/blob/main/03_dense_readouts.ipynb).

This equivalence reveals how standard classifiers learn from complex scenes. During training, the network implicitly scores every feature vector across the spatial grid, yet the dataset provides only a single image-level label for the whole input. In machine learning, training on an unlabelled collection of items with a single class label is known as multiple-instance learning (MIL). Each image acts as a bag, and the feature vectors in its grid serve as individual instances that remain unlabelled throughout training.

{% include alert.html type='info' title='Note' message='Strictly independent instances are only a working approximation here, since overlapping convolutional receptive fields and transformer self-attention share context across neighbouring regions, as we will see later. Still, the linear equivalence holds exactly, meaning every GAP classifier with a linear head already functions as a mean-aggregation MIL model.' %}


<details  markdown="1">
<summary>Where does multiple-instance learning come from?</summary>
Researchers originally formulated MIL in the late 1990s for drug discovery, where screening tests indicate whether a candidate molecule is active without revealing which of its possible three-dimensional conformations caused the reaction [<a href="#dietterich1997solving" data-ref="dietterich1997solving">Dietterich et al.</a>, <a href="#maron1998a" data-ref="maron1998a">Maron and Lozano-Pérez</a>]. In this setup, the candidate molecule acts as a bag, and each individual shape it can adopt counts as an instance inside that bag. Training labels apply only to the bag as a whole while the individual instances remain unlabelled.

The framework later became essential in digital pathology, where gigapixel tissue slides are too large for GPU memory to process in a single pass and signs of disease often hide in a tiny fraction of the slide. Marking every tumour cell by hand is impractical at scale, but clinical archives already pair each slide with a single patient diagnosis. Once the scan is cut into small tiles, a model can process the slide piece by piece as a bag of unlabelled tissue patches [<a href="#shao2021transmil" data-ref="shao2021transmil">Shao et al.</a>].
</details>

## Built-in diagnostics

The mean-aggregation MIL framing explains why GAP-based models may fail on multi-object scenes. On "Six objects" in {% include fig-ref.html id="fig-readout" %}, every model outputs a single image-level label even though its dense readout reveals all six subjects across the grid. Standard top-1 evaluation counts any other valid object in the image as an error [<a href="#beyer2020are" data-ref="beyer2020are">Beyer et al.</a>, <a href="#yun2021re-labeling" data-ref="yun2021re-labeling">Yun et al.</a>]. A common alternative is top-5 accuracy, but it is a poor workaround because its five guesses cannot even cover all six subjects in that image. Moreover, a ranked list of image-level scores never shows whether predictions come from distinct objects or surrounding context. On ImageNet, ResNet-50 achieves 80.3% top-1 accuracy, yet when GAP is bypassed it predicts the labelled class in at least one cell inside the bounding box [<a href="#russakovsky2015imagenet" data-ref="russakovsky2015imagenet">Russakovsky et al.</a>] on 94.3% of images, with similar rates across all evaluated GAP models [<a href="#karjauv2026rethinking" data-ref="karjauv2026rethinking">Karjauv</a>].

Image-level prediction after GAP does more than hide secondary objects. Since a plain spatial average gives every instance equal weight, strong local evidence over a small subject can be diluted by larger objects or surrounding textures. On "Pets indoors" in {% include fig-ref.html id="fig-readout" %}, most models output `sliding door` globally, ranking both animal categories lower, while the dense readouts reveal the cat and dog in their respective grid cells. A standard CAM [<a href="#zhou2016learning" data-ref="zhou2016learning">Zhou et al.</a>] heatmap for the top prediction highlights only `sliding door` evidence, leaving other objects hidden unless each class is queried in advance. The dense readout extends CAM to all classes by applying the linear head to every instance, exposing competing predictions across the grid in a single forward pass.

The same dilution appears at scale on ImageNet-A [<a href="#hendrycks2021natural" data-ref="hendrycks2021natural">Hendrycks et al.</a>], a benchmark of natural images collected specifically because they fool ImageNet classifiers. On this dataset, ResNet-50 reaches only 7.2% top-1 accuracy, but when GAP is bypassed it still predicts the true class in at least one grid cell on 38.9% of those images. Although 49 grid cells offer more chances to match the label than a single image-level guess, 38.9% remains far above chance. This suggests that class evidence is present in the grid but lost in the average.

### Isolating shortcuts and correlations

Shortcut learning is another well-documented challenge in which a classifier relies on co-occurring context [<a href="#geirhos2020shortcut" data-ref="geirhos2020shortcut">Geirhos et al.</a>]. In ImageNet `tench` images, an angler typically holds the fish, making the surrounding fingers a strong local cue for that class [<a href="#brendel2019approximating" data-ref="brendel2019approximating">Brendel and Bethge</a>]. In `bearskin` images, models also predict `bearskin` across cells covering the military uniform below the fur hat. Under single-label supervision, this behaviour follows directly from dataset statistics. A red tunic accompanies the `bearskin` label almost as consistently as the hat itself, giving the network no training signal to separate them.

Standard evaluations detect this reliance through image-level accuracy drops on modified benchmarks, while single-class heatmaps show only where one chosen label activates. A readout of all classes on the spatial grid at once separates regions that supply evidence for the true class from regions that support competing categories. It also reveals which classes take over when the object is removed.

Dense readouts combined with object removal measure how far these correlations extend across the grid. {% include fig-ref.html id="fig-shortcuts" %} shows that after the foreground object is cleanly removed, all tested models still output `tench` and `bearskin` as their top image-level prediction. Most models also still predict `dumbbell` locally without the dumbbells.

{% include posts/gap-mil-readout.html id="fig-shortcuts" variant="pair" wide=true labels="Object present|Object removed" items="tench|tench_removed:Tench;bearskin|bearskin_removed:Bearskin;dumbbell|dumbbell_removed:Dumbbell" caption="The object removed. Without the fish, the hat or the dumbbells, most models still predict the removed object in parts of the image. Hover a cell to compare the same position in both pictures, or pick a class to see its scores." %}

### Tracing adversarial attacks

Adversarial attacks add tiny pixel perturbations to alter the image-level output of a classifier without visibly altering an image [<a href="#madry2018towards" data-ref="madry2018towards">Madry et al.</a>]. A targeted projected gradient descent (PGD) attack computes pixel updates from the gradient of the image-level loss. Under GAP, each image-level logit equals the unweighted mean across all grid locations. As a result, the final prediction switches as soon as the spatial average for the target class overtakes the original class.

We can bypass GAP to expose how those updates change local predictions across the spatial grid, as shown in {% include fig-ref.html id="fig-attack" %}. Across twenty PGD steps on "Dog and cat", the perturbation shifts the image-level prediction from `German shepherd` towards `sombrero`. The perturbation does not affect every location uniformly. Specific instances switch to `sombrero` across iterations, and the image-level label can flip when the head assigns its top score for that class to only a small fraction of the instances. Some remaining locations may retain their initial top prediction while local logit shifts raise the spatial mean for `sombrero` above `German shepherd`.

{% include posts/gap-mil-readout.html id="fig-attack" variant="attack" wide=true items="dog_and_cat_pgd:Dog and cat" caption="A targeted attack towards <em>sombrero</em>, twenty steps of projected gradient descent. Drag along the strip of small grids to move through the steps. Red marks cells where the head predicts <em>sombrero</em>." %}

The count of `sombrero` cells does not grow steadily, since every step moves each pixel by the same fixed amount and can overshoot.


## Classifiers are implicit MIL

Every diagnostic example so far examines pretrained models at inference time. A sceptical reader might note that algebra alone does not explain why local logits align with real objects. The linear equivalence guarantees only that instance logits average to the image-level logit. Nothing in that identity prevents a network from outputting nearly uniform predictions across the grid, or noisy local scores that happen to cancel out in the mean.

At first glance, standard training gives the network no signal to separate instances either. Cross-entropy loss acts only on the single image-level logit vector. When this loss is backpropagated through GAP, every instance receives the exact same upstream gradient. On a single image, that uniform gradient carries no information about which vectors represent the labelled object and which cover background or competing subjects. In MIL, that ambiguity is the central credit-assignment problem of training on bags of unlabelled instances. Across a full dataset, however, those instances recombine across different bags. Target-class features co-occur consistently with the matching label, while unlabelled neighbours vary across images and appear under their own labels elsewhere. Over repeated updates, instances separate by category without any spatial supervision, provided two categories do not always appear together.

{% include fig-ref.html id="fig-live" %} puts this MIL training dynamic to a direct test. Each generated $5 \times 5$ grid acts as a bag of 25 spatial instances containing three to five distinct geometric shapes drawn from ten classes. During training, one visible shape is sampled uniformly at random as the sole bag label, leaving the remaining shapes unlabelled. That constraint imposes a strict ceiling on image-level accuracy. When a bag contains $n$ distinct classes, even an ideal classifier cannot predict which visible label was selected, capping expected top-1 accuracy at $1/n$. With three to five shapes per grid, that theoretical ceiling averages to about 26%. Image-level accuracy therefore stalls near that mark even after the model has learned to distinguish all ten shapes. In the dense readout before pooling, however, the network accurately classifies each instance that holds a shape as training progresses, purely from one random bag label per image.

{% include posts/gap-mil-live.html id="fig-live" caption="A toy demo that trains in your browser. Press Train. The model learns from one label per image. On the right, an image it has never seen: every cell shows the shape with its highest score. Shape cells turn teal when the head predicts the shape they hold and red when it does not, with stronger colour for higher scores. Empty cells still receive one of the ten shape classes, and those predictions are shown in grey. Hover or tap a cell for its six highest scores." %}

## CNNs vs. ViTs

Instances are never completely independent. Convolutional neural networks (CNNs) and vision transformers (ViTs) aggregate spatial context across an image in fundamentally different ways. In a CNN, each feature vector aggregates visual input from a local region of the image called its receptive field. As receptive fields expand with network depth, a final feature vector covers a wider area than its corresponding input patch. Its effective receptive field nevertheless remains tightly localised around the centre of that patch [<a href="#luo2016understanding" data-ref="luo2016understanding">Luo et al.</a>]. Each convolutional feature vector therefore responds mainly to visual patterns inside or directly adjacent to its own patch.

A ViT divides an image into patches and encodes each patch as a feature vector called a token. Self-attention allows every token to exchange information with every other token within a single layer, and some attention heads already aggregate global context across the entire frame early in the network [<a href="#raghu2021do" data-ref="raghu2021do">Raghu et al.</a>]. Even architectures that restrict full global attention distribute spatial context quickly. Swin-B shifts local attention windows across successive blocks, while MaxViT-B combines local windows with a sparse global grid. In both designs, context propagates across the whole image within a few layers.

{% include fig-ref.html id="fig-recap" %} below from a post on [LRP]({% post_url 2026-10-31-why-lrp-fails-quietly %}) demonstrates it. You can hover over the grid output on the left to see how the relevance for each individual feature vector flows back to the pixels.

{% include posts/label-free-lrp-stack.html id="fig-recap" model="resnet50" %}

That architectural split changes what the linear head predicts from individual instances. In a CNN, narrow local context often leaves an instance over an ambiguous object part with too little evidence to identify the whole object. Across the examples in {% include fig-ref.html id="fig-readout" %}, CNNs often predict incorrect or closely related classes over object edges and ambiguous parts. Dog breeds differ more in the head than in the body, and ResNet-50 predicts a related class more often in body instances than in head instances.

In transformer-based models, self-attention spreads dominant class evidence across the token grid, often propagating those features to ambiguous parts and even to background, while distinct foreground objects usually retain their own class predictions. {% include fig-ref.html id="fig-occlusion" %} shows where the background predictions come from. In all three images, the evaluated transformer-based models predict the true class across large parts of the grid before occlusion, yet it disappears from every instance once the object is hidden.

{% include posts/gap-mil-readout.html id="fig-occlusion" variant="pair" wide=true names="off" labels="Original|Occluded" image="off" items="elephant|elephant_occluded:Elephant;goldfinch|goldfinch_occluded:Goldfinch;snail|snail_occluded:Snail" caption="Three images with every cell under the object greyed out, read at the final layer. Hover a cell to compare both images, or pick a class to see its scores." %}

Results across the ImageNet validation set confirm how sharply the two families diverge. On unmodified images, Swin-B and MaxViT-B predict the ground-truth class in at least one background instance on 89.2% and 90.3% of images [<a href="#karjauv2026rethinking" data-ref="karjauv2026rethinking">Karjauv</a>]. The evaluated CNNs reach much lower rates, from 34.5% to 55.3%. Once the foreground box is masked out, Swin-B and MaxViT-B drop to 35.8% and 37.9%, close to the occluded CNN range of 24.6% to 34.7%. For most images, these transformers no longer predict the true class anywhere in the background once the object is hidden. Their background predictions reflect propagated foreground context more often than standalone shortcuts.

Residual connections make it possible to inspect that propagation across network depth in {% include fig-ref.html id="fig-layers" %}. The final linear head, applied to intermediate block outputs, reveals what class evidence has formed at each layer. Intermediate activations are out of distribution for the final head, so early readouts act as approximate probes and only the final block yields an exact decomposition of the image-level logits. ViT-M/16 GAP pools its patch tokens directly without a `[CLS]` token, allowing inspection across all twelve blocks. For Swin-B and ConvNeXt-B, intermediate features from the third stage pass through the stage-four downsampling layer before the linear head scores them, while fourth-stage blocks are scored directly.

{% include posts/gap-mil-readout.html id="fig-layers" variant="pair" wide=true names="off" image="off" labels="Original|Edited" models="vitm:ViT-M/16 GAP;swin:Swin-B;convnext:ConvNeXt-B" items="elephant_layers|elephant_occluded_layers:Elephant;goldfinch_layers|goldfinch_occluded_layers:Goldfinch;snail_layers|snail_occluded_layers:Snail;tench_layers|tench_removed_layers:Fish;dog_and_cat_layers|dog_and_cat_adv_layers:Attack" caption="Where the evidence for a class appears and how it spreads, read after each block with the final classifier. Each picture is shown next to an edited copy: the elephant, the goldfinch and the snail greyed out, the fish inpainted away, and the dog and cat after twenty steps of an attack towards <em>sombrero</em>, made against each model itself. Drag along the strip to move through the blocks. Red marks cells where the head predicts the class of the image. ViT-M/16 GAP is read after each of its twelve blocks on its 14 × 14 token grid, Swin-B and ConvNeXt-B after the blocks of their last two stages, through their own downsampling." %}

The layer-by-layer readouts separate foreground context propagation from shortcuts and adversarial attacks. In the elephant scene, elephant evidence appears over the animal in late blocks and then spreads across the bare walls and floor. Once the animal is greyed out, not a single feature vector scores highest for an elephant class at any depth (ImageNet splits elephants across `African elephant`, `Indian elephant`, and `tusker`), showing that those background predictions originate from the visible subject. In the fish scene, inpainting the tench away does not eliminate the label. Predictions for `tench` still emerge over the angler and the pond before spreading across the grid, exposing a learned contextual shortcut. Under twenty PGD steps towards `sombrero`, target predictions first appear on a handful of feature vectors and then multiply through the later blocks. In ViT-M/16 GAP and Swin-B, `sombrero` takes over most of the grid by the final block, including the feature vectors over the dog and cat. In ConvNeXt-B it stays mostly in the background, while the feature vectors over the animals often switch to similar dog-like and cat-like classes.

## The elephant in the room

It is time to talk about the elephant in the room, and not only the one in {% include fig-ref.html id="fig-occlusion" %}. Throughout this post, we have stepped around an obvious problem. In every dense readout so far, each instance is forced into the predefined label space because standard classifiers have no background or abstain option.

An explicit background class might seem like the obvious remedy. {% include fig-ref.html id="fig-background" %} tests that idea on the toy example from {% include fig-ref.html id="fig-live" %} by adding an eleventh output for background. Under single-label cross-entropy, an output class receives positive supervision only when training images carry its label. In the `Class only` mode, no image is ever labelled background. Training only pushes the eleventh logit down and the head keeps predicting shapes on background instances as in {% include fig-ref.html id="fig-live" %}. In the `As a label` mode, background is sampled as the bag label along with the other classes. The model then classifies most background instances correctly, though foreground accuracy drops because background always co-occurs with shapes and updates compete directly with shape classes. Only the `Empty images` mode resolves the conflict by including images without shapes labelled solely as background. The model then classifies background instances reliably while shape localisation stays intact. In classic MIL, these scenes correspond to negative bags that contain no positive instances.

{% include posts/gap-mil-live.html id="fig-background" mode="background" caption="The one-label toy with a background class. Pick how images are labelled and press Train. An empty cell is now correct (teal) when the head predicts background and wrong (red) when it predicts a shape. Compare <em>Class only</em> with <em>Empty images</em>." %}

Every training image in ImageNet carries one of the thousand foreground labels. The network never encounters a scene labelled as none of these. Even if we introduce images containing only background, this will not solve the problem for natural scenes as it did in the toy demo. Every background cell in the demo follows one simple noise pattern, allowing a single background output to separate it cleanly from the shapes. Real-world background is multimodal, spanning unrelated surfaces alongside countless unlabelled objects outside the dataset vocabulary. A single background class for all of that visual variety would require the encoder to collapse everything outside the target categories into a single region of feature space. A representative set of target-free images is itself ill-defined. Until architectures provide a dedicated mechanism to absorb or reject non-target regions during aggregation, dense readouts are best read as diagnostic evidence instead of calibrated local labels.

## Practical recommendations

Once a classifier is viewed as a multiple-instance learner, one standard habit in vision transformers becomes hard to justify. Most ViTs still borrow a learnable `[CLS]` token from language models [<a href="#dosovitskiy2021an" data-ref="dosovitskiy2021an">Dosovitskiy et al.</a>]. This token aggregates information throughout the transformer layers and is used for the final classification. Unlike GAP, this aggregation lacks the additive property and offers no accuracy advantage in supervised classification, as an ablation study in the original ViT paper shows. A vision transformer trained with GAP and a single linear head achieves the same accuracy and keeps the dense readout intact.

The same principle carries over to frozen self-supervised models such as DINOv2 and DINOv3. Their ViT backbones were pretrained with a `[CLS]` token, yet downstream classifiers do not have to keep it. A linear head can instead be trained on the global average of the final patch tokens.

{% include alert.html type='info' title='Note' message='Many GAP implementations apply a layer normalisation after pooling, such as the `fc_norm` layer in timm vision transformers. The dense readout then stays exact only if every token is centred on its own channel mean and divided by the standard deviation of the token average. A layer normalisation before pooling keeps the readout exact without that adjustment.' %}

For existing GAP classifiers, the dense readout also changes how errors are audited. Whenever a model fails on a complex scene, the instance scores separate genuine visual mistakes from pooling dilution and contextual shortcuts. That check takes a single forward pass and relies solely on the weights already inside the network.

How classifiers should handle background remains an open problem. Without a background output, the linear head assigns every instance one of the classes in its fixed label set, whether the corresponding patch covers an object or unrelated background. In the evaluated transformers, self-attention also propagates evidence from the dominant object into background tokens. When dense readouts serve as a diagnostic, a background token can receive context from another subject in the scene and be classified as that subject. This propagation helps on ambiguous parts of an object, but it also makes contextual shortcuts harder to separate from local evidence. A dedicated background output or a mechanism to ignore non-target regions would help, though defining a general background class in practice remains unclear.

Dense readouts still come with clear boundaries. Their resolution is fixed by the final feature grid, which is too coarse to trace precise object boundaries and cannot replace a dedicated detector or segmentation model. Pixel-level attribution methods such as LRP can refine individual grid scores back to the input image when finer detail is needed (more on this in an earlier [post]({% post_url 2026-10-31-why-lrp-fails-quietly %})). Local class scores remain diagnostic evidence, and neighbouring instances always share some context through the encoder.

Even within those limits, the MIL view reframes a standard component of modern vision networks. GAP is not a neutral summary step at the end of a classifier. It is an explicit aggregation rule that compresses a coarse spatial reading of a scene into one label, carrying all the blind spots of an unweighted mean. The dense readout exposes the spatial evidence standard classifiers already compute across the frame and makes pooling itself an object of analysis.

## References

{%- capture references -%}
Dietterich, T. G., Lathrop, R. H., & Lozano-Pérez, T. | 1997 | Solving the Multiple Instance Problem with Axis-Parallel Rectangles;
Maron, O., & Lozano-Pérez, T. | 1998 | A Framework for Multiple-Instance Learning;
Lin, M., Chen, Q., & Yan, S. | 2014 | Network In Network;
Russakovsky, O., et al. | 2015 | ImageNet Large Scale Visual Recognition Challenge;
Zhou, B., Khosla, A., Lapedriza, A., Oliva, A., & Torralba, A. | 2016 | Learning Deep Features for Discriminative Localization;
Luo, W., Li, Y., Urtasun, R., & Zemel, R. | 2016 | Understanding the Effective Receptive Field in Deep Convolutional Neural Networks;
Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. | 2018 | Towards Deep Learning Models Resistant to Adversarial Attacks;
Brendel, W., & Bethge, M. | 2019 | Approximating CNNs with Bag-of-local-Features Models Works Surprisingly Well on ImageNet;
Beyer, L., Hénaff, O. J., Kolesnikov, A., Zhai, X., & van den Oord, A. | 2020 | Are We Done with ImageNet?;
Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. | 2020 | Shortcut Learning in Deep Neural Networks;
Dosovitskiy, A., et al. | 2021 | An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale;
Hendrycks, D., et al. | 2021 | Natural Adversarial Examples;
Raghu, M., Unterthiner, T., Kornblith, S., Zhang, C., & Dosovitskiy, A. | 2021 | Do Vision Transformers See Like Convolutional Neural Networks?;
Shao, Z., Bian, H., Chen, Y., Wang, Y., Zhang, J., Ji, X., & Zhang, Y. | 2021 | TransMIL: Transformer Based Correlated Multiple Instance Learning for Whole Slide Image Classification;
Yun, S., Oh, S. J., Heo, B., Han, D., Choe, J., & Chun, S. | 2021 | Re-Labeling ImageNet: From Single to Multi-Labels, from Global to Localized Labels;
Karjauv, A. | 2026 | Rethinking Global Average Pooling: Your Classifier Is Secretly a Multi-Instance Learner;
{%- endcapture -%}

{% include reference.html ref=references %}
