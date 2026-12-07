# xxm design

## Purpose

`xxm` is a lightweight JAX package for statistical modelling, with an initial focus on hidden Markov models, linear dynamical systems, switching linear dynamical systems, and related models.

The package is inspired by functionality in [`ssm`](https://github.com/lindermanlab/ssm) and [`dynamax`](https://github.com/probml/dynamax), but aims to remain smaller, more explicit, and easier to inspect. The goal is not to provide a general probabilistic-programming framework, but clear implementations of a focused family of statistical models and the reusable mathematical machinery that supports them.

`xxm` is still pre-release. APIs and architectural assumptions may change directly when the design improves. Backwards compatibility and deprecation machinery are not priorities until a stable API is intentionally declared.

This document is the source of truth for architecture, engineering principles, coding style, conventions, and testing practices.

Mathematical definitions, derivations, and algorithmic explanations belong in `docs/math.md`.

## Design philosophy

The codebase follows a few general rules:

* Keep the package small, explicit, and easy to understand.
* Prioritize mathematical and numerical correctness and interpretability.
* Prefer simple implementations over clever abstractions.
* Avoid unnecessary indirection, framework-like machinery, and runtime dispatch.
* Extend existing concepts instead of creating parallel ways of doing the same thing.
* Add dependencies only when they provide substantial value.
* Keep important inference and optimization algorithms inspectable.
* Fail loudly on invalid states rather than silently repairing scientifically ambiguous inputs.
* Prefer immutable data and pure transformations.
* Prefer composition and generic functions over inheritance.
* Prefer symmetry where it reflects the mathematics, but do not force it where the mathematics differs.
* Abstractions should reflect genuine mathematical structure, not impose uniform interfaces on fundamentally different objects.
* Keep state inspectable and unsurprising.
* Prefer clarity until measured performance justifies additional complexity.

Abstract repeated structure only when it represents a genuine shared mathematical operation and improves clarity or extensibility. Similar-looking control flow alone is not sufficient reason for abstraction.

Protocols are useful for small capability-oriented interfaces, such as posterior moments or emission capabilities. Prefer focused protocols over broad model hierarchies.

## Architecture

### Mathematical and model organization

`xxm` separates **mathematical representations, generative models, and inference algorithms** into:

- `core.dists` defines normalized probability distributions and their probabilistic operations.
- `core.potentials` defines unnormalized factors, their algebra, and operations such as conditioning, weighting, and expectations.
- `core.latents` defines parameterized generative components, including their distributions, sampling, and conversion to potentials.
- `core.inference` provides reusable algorithms that operate on mathematical representations to compute posterior distributions, marginals, and related quantities.
- `core.optim` provides reusable numerical optimization and parameter-fitting routines.

Mathematical objects own operations intrinsic to their representation, while inference algorithms remain independent of the generative models that produced their inputs.

Model families compose these reusable components and organize their own responsibilities:

- `core` defines the generative model and its parameters.
- `inference` constructs model-specific inference problems and coordinates posterior updates.
- `learning` updates parameters and orchestrates repeated inference and fitting.
- `init` constructs useful starting models.
- `model` exposes the user-facing API.

### Inference 

Inference is organized around **potentials** which are objects that represent factors of unnormalized probability densities. They are often represented in log space for mathematical convenience. Their fundamental mathematical operations, including addition of log potentials, weighting, and expected log evaluation, belong to the potential representations themselves. Generative components construct potentials from their parameters. Specialized algorithms then consume, evaluate or combine potentials for inference and learning.

For structured variational inference, the central operation is to **hold some posterior factors fixed, take expectations of the relevant log potentials, and update the remaining factors**. Repeating this operation produces model-specific coordinate-ascent procedures. Fixed model factors and reusable calculations may be retained in lightweight inference contexts, while the changing posterior factors remain explicit.

This separation makes compositionality arise from **compatible mathematical representations and operations**, rather than universal inference interfaces or generic orchestration frameworks. Model families remain free to implement their own update schedules, approximations, and learning procedures while sharing the underlying mathematics.

The guiding principle is to **centralize reusable mathematics, keep algorithms independent of model composition, and leave model-specific orchestration explicit and lean**.

### Batch semantics

Reusable mathematical objects in `core` may support arbitrary leading batch dimensions representing independent copies of the same object.

For an object with intrinsic shape `E`, the canonical layout is

```text
(*B, *E)
```

where `*B` is the complete `batch_shape`.

Batch dimensions are structural but semantically anonymous in generic core code. Model-family code may assign meaning to particular batch axes, such as discrete state, but that meaning should not leak into otherwise generic core objects.

A reusable core wrapper may reserve trailing batch axes of an underlying generic mathematical object as intrinsic semantic dimensions. For example, a state-conditioned wrapper with structural batch `*B` stores a generic distribution batched as `(*B, K)`, while exposing only `*B` as its own `batch_shape` and treating `K` as its intrinsic state axis. Generic wrapper batch operations act only on `*B`; state-specific operations are explicitly named, such as `conditional` and `permute_states`.

Operation-specific dimensions follow the object's batch dimensions. In particular, samples and temporal values use the conventions

```text
samples          (*B, *S, ...)
temporal values  (*B, T, ...)
```

For unbatched objects, `*B=()`, so familiar shapes such as `(T, D)` remain unchanged.

Generic `batch.concatenate` joins an existing batch axis.


#### Batch API

Most objects in xxm can be batched for common operations. These objects subclass `batch.Batched` and declare annotated fields and a `batch_shape` property; the base turns it into a frozen dataclass registered as a PyTree and provides the methods above, `_replace`, and `dtype`/`astype` over its floating-point leaves. Data containers whose observations may be integer counts override `dtype` and `astype`. Type bounds and protocols use the structural `batch.Batchable`.

The batch-manipulation API provides consistent methods like:


```python
@property
def batch_shape(self) -> tuple[int, ...]: ...


def select(self, index) -> Self: ...
def item(self, index=None) -> Self: ...
def broadcast(self, shape, axis: int = 0) -> Self: ...
def squeeze(self, axis=None) -> Self: ...
def permute(self, permutation, axis: int = 0) -> Self: ...
def move_axis(self, source: int, destination: int) -> Self: ...
def reshape(self, batch_shape) -> Self: ...
def gather(self, indices) -> Self: ...
```

These operations refer only to batch dimensions:

* `select` indexes batch dimensions and always returns the same object type, even if all batching is removed.
* `item` returns exactly one batch item with `batch_shape == ()`; `get` is left to collections, where it returns one session, and to `Sequences`, where it returns one unpadded array.
* `broadcast` explicitly inserts replicated batch dimensions.
* `squeeze` removes singleton batch dimensions.
* `permute` reorders entries along a batch axis.
* `move_axis` reorders batch axes.
* `reshape` reshapes batch dimensions, preserving their total size.
* `gather` picks one entry of the last batch axis per index: batch `(*P, K)` and integer indices `(*P, *Q)` give batch `(*P, *Q)`.

Operations over several objects stay module functions in `batch`: `concatenate`, `where`, and `cartesian_broadcast`.

Generic names are reserved for batch operations. Analogous operations on intrinsic dimensions use qualified names such as `squeeze_input`, `permute_variables`, or `permute_motifs`.


#### Naming

Short, unqualified structural names such as `squeeze`, `permute`, and `move_axis` refer to batch dimensions when an object is batchable.

When an object supports object-specific meaningful dimensions, operations on those intrinsic dimensions use a qualifier that names the affected structure, for example:

- `permute` works on batch and `permute_variables` works on object-specific latent variables
- `squeeze` works on batch and `squeeze_input` works on oject-specific input dimentions.
- similarly for other opperations such as reshape, flatten, etc.

The main operation should generally come first and the qualifier second. This keeps related operations grouped naturally in autocomplete and makes the distinction between generic batch manipulation and object-specific structure explicit.

The same principle applies to specialized variants of mathematical operations: the base operation remains first and the qualifier describes the special behavior, as in `expected_log_prob` and `expected_log_prob_broadcast`.

Names with semantic meaning such as `permute_states` are appropriate only when states are intrinsic to that abstraction. Generic core objects should not acquire such names merely because a model family happens to interpret one of their batch axes as states.

#### Explicit batch alignment

Ordinary mathematical operations should not rely on incidental JAX broadcasting to reconcile different object batch shapes. Batch structure should be explicitly aligned by the caller.

Three concepts remain distinct:

```text
ordinary operation   aligned batch semantics
broadcast(...)       changes an object's batch structure
*_broadcast(...)     explicitly requests broader or Cartesian evaluation
```

Operations that reduce a batch dimension should take the reduced axis explicitly rather than assigning semantic meaning to a particular batch position.

Sequential algorithms may internally move, flatten, or vectorize axes for efficient JAX execution, but those implementation details should not affect the external batch-major representation.

Posterior and marginal objects produced by core inference follow the same rules as other core mathematical objects: their batch axes remain generic, and model-family code is responsible for interpreting them.

### Timing

In sequential models, quantities indexed by time $t$ are interpreted as belonging to the state being entered at that time. In particular, LDS dynamics use the convention $x_t \mid x_{t-1}, u_t$, so `inputs[t]` affects the transition from `x[t-1]` into `x[t]`; `inputs[0]` is therefore a boundary value unused by autonomous initial-state dynamics, while `inputs[1:]` align with the $T-1$ latent transitions. Transitions and AR emissions use `inputs[t]` at the target time. The same incoming-state convention should be used consistently for other time-indexed latent variables or controls whenever possible.


### Repository structure

The repository uses a standard `src` layout:

```text
xxm/
├── pyproject.toml
├── README.md
├── LICENSE
├── .gitignore
├── .pre-commit-config.yaml
│
├── src/
│   └── xxm/
│
├── tests/
├── docs/
│   ├── design.md
│   └── math.md
└── notebooks/
```

The package layout is:

```text
src/xxm/
├── __init__.py
├── py.typed
│
├── core/
│   ├── __init__.py
│   ├── affine.py
│   ├── align.py
│   ├── posteriors.py
│   │
│   ├── chains/
│   │   ├── __init__.py
│   │   ├── discrete.py
│   │   └── gaussian.py
│   │
│   ├── dists/
│   │   ├── __init__.py
│   │   ├── categorical.py
│   │   ├── gaussian.py
│   │   └── poisson.py
│   │
│   ├── emissions/
│   │   ├── __init__.py
│   │   ├── continuous.py
│   │   └── discrete.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── discrete.py
│   │   └── gaussian.py
│   │
│   └── optim/
│       ├── __init__.py
│       ├── gaussian.py
│       ├── kmeans.py
│       ├── poisson.py
│       ├── newton.py
│       └── loop.py
│
├── hmm/
│   ├── __init__.py
│   ├── model.py
│   ├── core.py
│   ├── inference.py
│   ├── learning.py
│   └── init.py
│
├── arhmm/
│   ├── __init__.py
│   ├── data.py
│   ├── emissions.py
│   ├── model.py
│   ├── core.py
│   ├── inference.py
│   ├── learning.py
│   └── init.py
│
├── lds/
│   ├── __init__.py
│   ├── model.py
│   ├── core.py
│   ├── inference.py
│   ├── learning.py
│   └── init.py
│
└── slds/
    ├── __init__.py
    ├── model.py
│   ├── core.py
    ├── inference.py
    ├── learning.py
    └── init.py
```

`core` contains reusable mathematical building blocks. `hmm`, `arhmm`, `lds`, `slds`, and future sibling packages contain complete model families built from those components.

### Dependency direction

Dependencies should remain simple and mostly one-way:

```text
core
 ↓
hmm / arhmm / lds / slds / ...
```

More precisely:

* `core` does not depend on complete model families;
* HMM, AR-HMM, and LDS depend on reusable mathematical components in `core`;
* HMM, AR-HMM, and LDS should not depend on one another;
* SLDS initialization may compose AR-HMM or LDS initialization and fitting routines where this is mathematically useful;
* model components do not depend on inference algorithms;
* inference does not depend on learning;
* learning may depend on model and inference;
* plotting, data loading, and project-specific analysis do not belong in the core modelling dependency graph.

Circular dependencies should be treated as an architectural problem rather than worked around with dynamic imports.

### Public API

`xxm` is research-oriented and does not strongly hide its implementation. Lower-level mathematical components remain accessible for inspection, experimentation, composition, and extension.

Package `__init__.py` files and explicit `__all__` definitions provide the recommended and discoverable API.

Principles:

* `__init__.py` files act as API manifests rather than implementation modules.
* Recommended symbols are re-exported from semantic namespaces such as `xxm.hmm`, `xxm.lds`, `xxm.slds`.
* Deeper modules remain ordinary usable Python modules.
* Highly technical implementation details may use leading underscores where useful.
* Internal code imports definitions from their owning modules rather than back through package facades.
* Avoid lazy imports, dynamic exports, generated namespaces, automatic discovery, and import-time side effects.
* Recommended APIs should be easy to discover through normal IDE completion and static analysis.
* Until the first stable release, APIs may change directly.

Model-family namespaces expose the core model representation together with the functions needed to initialize, infer, fit, sample from, and inspect it. Algorithm-specific names remain explicit at this level, for example `infer_exact`, `infer_laplace`, or `fit_variational_em`.

`__init__.py` manifests stay small and user-facing. They export what a user names directly: facades, result types, parameter schemas, core models and posteriors, and the main entry points to initialize, infer, and fit. Building blocks that users only receive or that serve the implementation, such as abstract bases, collection types, and helper routines, are not re-exported; they remain importable from the modules that define them.

For example:

```python
import xxm.hmm as hmm

model = hmm.init_gaussian_via_kmeans(...)
fit = hmm.fit_em(model, observations, ...)
posterior, log_normalizer = hmm.infer_exact(
    fit.model,
    observations,
)
```

In addition, each supported concrete model has a lightweight facade class, such as `GaussianHMM` or `PoissonLDS`. These classes wrap the corresponding core model without introducing a second parameter representation.

Facade classes provide a compact model-oriented API:

* `from_params` constructor hides unnecessary nesting in the core representation;
* `via_*`, `from_*`, and `from_single_*` constructors build starting models (see [Initialization](#initialization));
* `sample` generates data from the model
* `infer` invokes the inference algorithm appropriate for that concrete model
* `fit` invokes its corresponding learning procedure
* `model` exposes the wrapped core model when lower-level composition or algorithm-specific access is needed

For example:

```python
import xxm

data = xxm.DatasetCollection.from_datasets((xxm.Dataset.from_array(observations),))
model = xxm.GaussianLDS.via_pca(key, data, latent_dim=3).get()

fit = model.fit(data, num_iters=50)

latent = fit.inferred.latent_posterior().mean
predicted = fit.inferred.observation_mean().get()
```

The facade API improves discoverability and removes the need for users to map concrete model types to their corresponding inference and learning functions. It does not replace the model-family API: explicit algorithmic functions and core model representations remain recommended interfaces when finer control, composition, or inspection is useful.

Facade methods should remain thin wrappers around the existing model-family implementation. They should not duplicate model state, introduce runtime algorithm dispatch, or grow into a separate modelling framework.

Low-level inference returns a numerical `InferenceState` containing the model, posterior, and objective. A core model with batch `*M` and a `Dataset` with batch `*D` produce a posterior with Cartesian batch `(*M, *D)`. Objectives and parameter fitting pool all dataset axes while preserving the model batch.

The facades represent singular, unbatched models. Their `via_*`, `infer`, and `fit` methods accept a `DatasetCollection`. Facade inference returns an immutable host-side `Inferred` owning the facade model, raw posterior, and normalized source collection. Fitting returns `Fit(inferred, objective_trace)`, including the initial objective in the trace. Model-family algorithms retain explicit `.single()` constraints until their multi-session implementations are provided.

Temporal object store temporal values `(*B, T, *D)`, exposes the dense horizon as `max_steps`, and owns a `Lengths` object with `values` shaped `(*B,)`. Use `lengths.transitions()` for transition time and `lengths.clear(values)` to exclude padding.

`Dataset` composes observations and inputs as matching `Sequences`, plus whole-timestep visibility `visible` with shape `(*B, T)`. Standalone and working datasets retain arbitrary batch shapes. `DatasetCollection.from_datasets` promotes an unbatched trajectory to batch `(1,)`, rejects source batches of rank greater than one, and pads every session to a common dense horizon. Observation dimensions remain session-specific; input dimensions must agree. `Dataset.pad_time` appends zeros and false visibility without changing structural lengths or existing values.

`DatasetCollection` geometry is derived from static array shapes. Shared-space objects pool in session order to batch `(*M, P)`, preserving model batch `*M`; session selection slices only the pooled sequence axis. `DatasetCollection.pool_batchables` joins session-aligned common-space objects; `select_session` selects one session while preserving the model batch prefix.


`Dataset.inputs` contains `(*B, T, D_u)` fully known inputs. Inputs enter transition logits, latent dynamics means, and continuous emission linear predictors additively. An input-taking component owns a fixed selector $G$ of shape $(D_s,D_u)$ and learns coefficients only on $v=Gu$. A selector with zero rows means the component ignores inputs, so input-free models use the same representation without a separate code path. Component facades expose `*_channels` routing to set each concrete selector.

Temporal accessors return `Sequences`, whose `get(index)` retrieves one cropped array on the host. A normalized single trajectory requires `get()`. `unpack()` is a convenience for unbatched or flat sequences, and `stack()` constructs rectangular batch hierarchies.

Data, facades, and their results are inspectable: `repr` gives a compact text summary labelled with property names, and notebooks render the same summary as a markdown table labelled with math symbols. Summaries report structure and dimensions, never array values, and remain valid under tracing. Family dataclasses inheriting a summary pass `repr=False`.

### Initialization

Starting models are constructed in each family's `init.py` and exposed on facades:

* `via_*` constructors, such as `via_kmeans` and `via_pca`, initialize one independent model per session from observations. When initialization passes through another model, `via_*` is only a thin composition of public steps (source construction, fitting, and `from_*`), so each step can also be run and inspected on its own.
* `from_*` constructors, such as `from_lds` and `from_slds`, transfer an inferred source collection, such as `fit.inferred`, one-to-one by session without fitting, and may reuse its posterior. `from_single_*` transfers one inferred source. Both stay thin; transfer logic lives in the target family's `init.py`.
* `init_<subtype>_via_*` and `init_<subtype>_from_*` are the corresponding model-construction functions in `init.py`; generic transfers may omit the subtype. Private constructors retain a leading underscore.
* Intermediate estimates that are not model latents, such as the PCA pseudo-latents an AR-HMM is fitted to before transfer to an SLDS, are plain `DatasetCollection`s.


## JAX and model representation

`xxm` is JAX-first. All main classes must be jax-friendly and all main algorithms jax-jittable.

### Model representation

Model objects should be lightweight immutable PyTrees.

Batched objects inherit `batch.Batched`. `NamedTuple` is a good default for other plain records. Other immutable PyTree-friendly structures are appropriate when they provide a concrete benefit.

Model state should represent the mathematical model directly rather than an optimizer-specific encoding.

Transformations return updated objects rather than mutating existing ones. This includes:

* parameter fitting;
* permutation;
* dtype conversion;
* selection;
* covariance regularization;
* optimization steps.

Hidden mutable numerical state should not be required by core algorithms.

### Probability representation

Represent quantities in the parameterization natural to the model and computation:

* categorical probabilities are stored as probabilities;
* log probabilities are used locally where numerical stability requires them;
* Gaussian parameters use means and covariances or canonical potentials according to the mathematical object represented;
* Poisson log-linear models may store log rates or linear predictors, with rates exposed as derived quantities;
* optimizer-specific unconstrained parameterizations remain local to optimization code.

Do not impose a package-wide rule that all probability-related quantities must live in log space.

### JAX execution

* Use `jax.Array` for numerical array annotations.
* Prefer pure functions and immutable PyTree-compatible objects.
* Pass model parameters and numerical state explicitly.
* Avoid hidden global numerical state.
* Write numerical code that composes naturally with `jax.jit`, `jax.vmap`, and automatic differentiation.
* Avoid Python control flow that depends on traced array values.
* Keep array shapes and static configuration clear.
* Do not enable global JAX configuration such as x64 mode at package import.
* Core routines should be JIT-compatible, but compilation policy should generally remain under caller control rather than being hidden behind internal `jax.jit` wrappers.

Host-side orchestration is appropriate where necessary, but should remain separate from compiled numerical kernels. Progress reporting, multi-start bookkeeping, and user-facing convenience logic should not obscure the numerical algorithm.

### Randomness

Random functions take an explicit JAX key, conventionally as the first argument when randomness is intrinsic to the operation.

Functions split keys locally and deterministically. Reusing a key for independent random operations is a bug.

### Array conventions

Unless a mathematical object requires otherwise:

* structural batch dimensions come first;
* operation-specific axes follow the structural batch prefix, so temporal values use `(*B, T, ...)` and generic samples use `(*B, S, ...)` where applicable;
* semantic axes such as state, category, motif, variable, input, and output dimensions are determined by the abstraction that owns them;
* variable and output dimensions are trailing axes;
* distribution batch dimensions precede event dimensions;
* matrices use trailing `(output_dim, input_dim)` or `(variable_dim, variable_dim)` axes.

Sequential algorithms may internally move time to the leading axis for `scan` or related JAX operations, but public values remain batch-major.

Shape comments are encouraged where they make non-obvious tensor algebra easier to inspect.

## Naming and signatures

Names should follow standard statistical terminology while remaining readable to someone comparing the implementation with the mathematics.

### Vocabulary

* Prefer descriptive names such as `forward_probs` over one-letter algorithm names such as `alpha`.
* Use `prob` and `probs` consistently as abbreviations.
* Use zero-based indexing in mathematical explanations and implementation comments.
* Prefer `num_states`, `num_lags`, `latent_dim`, `input_dim`, `output_dim`, and `variable_dim` consistently according to meaning. Use `max_steps` for the dense horizon of a realized temporal object and `num_steps` when requesting or constructing exactly N new positions.
* Distinguish parameters, moments, potentials, messages, and marginals rather than using generic names such as `values` where the distinction matters.

### Function families

Use consistent verbs:

* `via_*`, `from_*`, `from_single_*`, `init_*` — construct starting models (see [Initialization](#initialization));
* `from_params` — construct directly from explicit parameters;
* `infer_*` — compute posterior quantities for fixed model parameters;
* `fit_*` — run an iterative learning procedure;
* `*_step` — perform one learning or optimization iteration;
* `sample` — draw from a distribution or generative model;
* `log_prob`, `log_likelihood`, `log_joint` — evaluate the corresponding mathematical quantity;
* `compute_*` — construct a derived mathematical object when a more specific verb is not clearer.

### Parameter ordering

Prefer consistent argument order across model families. Not every function uses every category, but comparable functions should align.

Algorithm controls such as iteration counts, tolerances, line-search limits, regularization strengths, and progress settings should generally be keyword-only once the primary mathematical arguments are supplied.

## Numerical fitting and optimization

Low-level fitting routines should expose the statistical problem directly.

* Prefer closed-form solutions when available.
* Iterative optimization should expose meaningful convergence controls.
* Regularization should be explicit in the relevant fitting API.
* Numerical stabilization such as jitter or covariance floors should be explicit and scientifically interpretable.
* Avoid silent fallback to a different algorithm.
* Degenerate states or zero effective sample counts should have deliberate, tested behavior rather than accidental NaNs or hidden repairs.

Generic optimization machinery such as Newton search and line search should remain separate from model-family learning algorithms.

## Testing

Tests are part of the scientific design, not only software verification.

The suite should remain deterministic, readable, and fast enough to run routinely.

### Mathematical tests

* Test known analytical solutions.
* Compare chain inference with dense reference calculations where practical.
* Test sufficient-statistic and fitting formulas against hand-computable cases.
* Test limiting and degenerate cases explicitly.
* Prefer small arrays that make expected results easy to inspect.

### Model-family tests

* Test initialization, inference, one learning step, fitting, sampling, and permutation where applicable.
* Test reductions between model families when mathematically exact, such as a one-state switching model reducing to a non-switching model.
* Test objective or ELBO behavior where monotonicity is theoretically expected.

### JAX tests

* Test representative numerical routines under `jax.jit`.
* Test eager and JIT results for numerical agreement.
* Test `vmap` or differentiation where the API is intended to support them.
* Do not require every trivial accessor to have its own JIT test.

### API tests

* Test imports through recommended package namespaces.
* Ensure important examples exercise the recommended API.

### General testing rules

* Use fixed random keys.
* Prefer exact or analytical references over comparing one implementation with another implementation of the same algorithm.
* Keep tolerances explicit.
* Add regression tests for real bugs that could plausibly recur.
* Avoid large stochastic simulations when a small deterministic case tests the same property.
* Avoid excessive mocking and test-framework machinery.
* Do not chase a coverage percentage as a goal in itself.

## Typing and coding style

Typing should improve clarity and catch structural mistakes without turning the codebase into a typing experiment.

* Use inline type annotations where they clarify interfaces or important internal boundaries.
* Use `jax.Array` for array values.
* Use `typing.Self`, generics, and protocols when they materially improve correctness or reuse.
* Avoid complicated type-level encodings of array shapes.
* Avoid `Any` unless there is a strong reason.
* Generic APIs should type-check under Pyright.
* Ship a `py.typed` marker.

Static typing does not replace numerical validation or tests.

The implementation favors readable, idiomatic Python and static modular design.

* Prefer single quotes.
* Use blank lines to separate logical steps.
* Keep functions focused and reasonably small.
* Avoid deeply nested conditionals; move distinct logic into focused functions.
* Prefer module imports when they make implementation ownership clearer.
* Direct symbol imports are appropriate for vocabulary used heavily in annotations or signatures.
* Prefer absolute imports across package boundaries.
* Avoid import-time side effects.
* Avoid unnecessary classes; use light OO around immutable mathematical objects.
* Keep equations and tensor operations visible rather than wrapping every expression in helpers.
* Use comments for non-obvious reasoning, shape conventions, or numerical considerations rather than narrating obvious code.
* Code docstrings should connect mathematical notation to implementation names.

Docstrings should be concise for straightforward objects and more detailed where they connect implementation with mathematical notation or explain a non-obvious numerical algorithm.

## Documentation

Documentation has distinct roles:

* `README.md` — installation, a minimal introduction, and the shortest path to using the package;
* `docs/design.md` — engineering principles, architecture, API conventions, and development practices;
* `docs/math.md` — mathematical models, derivations, inference, and learning algorithms;
* notebooks — executable examples and exploratory demonstrations.

Avoid duplicating long mathematical derivations in both `math.md` and Python docstrings. Docstrings should provide enough notation to connect code with the mathematical reference.

## Performance

JAX compilation changes the cost model of the package, so performance work should distinguish compilation cost from execution cost.

* Avoid repeated recompilation caused by accidental changes in static structure.
* Keep model PyTrees structurally stable across fitting iterations.
* Use batching and `vmap` where they naturally express independent repeated computation.
* Benchmark representative workloads before introducing complex performance machinery.
* Keep compilation outside tight user loops where practical without internally forcing compilation policy.
* Do not prefer a more sophisticated implementation merely because it appears more vectorized.

Readability should only be traded for performance when the gain is meaningful and the mathematical behavior remains testable and documented.


## Storage

Concrete facades own canonical `to_params()` / `from_params(params)` inverses.
They expose stored mathematical parameters, preserving numerical values,
shapes, dtypes, emission order, and all sessions. HDF5 model loading uses
only `from_params`, with no separate reconstruction implementation.

All transfers and I/O run on the host. No arbitrary Python objects, PyTree
definitions, callables, fitting configuration, or optimization history are
stored.

## Scope and dependencies

`xxm` models statistical arrays. It is not intended to become a general data-management or experimental-analysis package.

The dependency surface should remain small. A dependency is justified when it provides substantial scientific or engineering value that would be costly or error-prone to reproduce locally.

Core modelling code should avoid dependencies on:

* plotting libraries;
* dataframe libraries;
* experiment-management frameworks;
* project-specific data containers.

Real-data workflows may motivate adjacent utilities, but they should enter `xxm` only when they are broadly useful for fitting, diagnosing, or interpreting the supported models.

Examples that may eventually belong include:

* model-specific diagnostic summaries;
* state-alignment helpers;
* posterior predictive utilities;
* concise model visualization helpers.

Project-specific loading, preprocessing, experiment metadata, publication plotting, and bespoke analysis pipelines should remain downstream.

Real-data applications should pressure-test the modelling API rather than expand `xxm` into a general analysis framework.

## Development tooling

The local development loop should be small and reproducible.

The standard tools are:

* Ruff for linting and formatting;
* Pyright for static type checking;
* Pytest for tests;
* pre-commit for routine local checks;
* GitHub Actions for CI.

Avoid overlapping tools that solve the same problem.
