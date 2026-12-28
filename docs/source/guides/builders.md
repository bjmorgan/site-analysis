# Using the Builder Pattern

The `site_analysis` package uses the Builder pattern as its primary interface for creating `Trajectory` objects. This guide explains how to use the `TrajectoryBuilder` class to set up your analysis.

## Overview of the Builder Pattern

The builder pattern provides a step-by-step approach to creating complex objects. Instead of passing many arguments to a constructor, you chain method calls to configure your object before building it:

```python
trajectory = (TrajectoryBuilder()
    .with_structure(structure)
    .with_mobile_species("Li")
    .with_spherical_sites(centres=centres, radii=2.0)  # Single radius for all sites
    .build())
```

This approach offers several advantages:
- Clear, readable code that follows a logical setup sequence
- Optional parameters can be easily added or omitted
- Complex configurations remain manageable
- Validation can happen at build time

## Basic Usage

### Essential Components

Every trajectory needs at minimum:
1. A structure to define atom indices
2. Mobile species to track
3. Site definitions

Here's the simplest possible example:

```python
from site_analysis import TrajectoryBuilder
from pymatgen.core import Structure

# Load a structure that defines atom indices
structure = Structure.from_file("structure.cif")

# Define site centres (fractional coordinates)
site_centres = [[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]]

# Build the trajectory with a single radius for all sites
trajectory = (TrajectoryBuilder()
    .with_structure(structure)
    .with_mobile_species("Li")
    .with_spherical_sites(centres=site_centres, radii=1.5)  # Same radius for all sites
    .build())
```

### Method Chaining

The builder methods return `self`, allowing you to chain calls:

```python
builder = TrajectoryBuilder()
builder.with_structure(structure)
builder.with_mobile_species("Li")
builder.with_spherical_sites(centres=centres, radii=2.0)
trajectory = builder.build()

# Equivalent to:
trajectory = (TrajectoryBuilder()
    .with_structure(structure)
    .with_mobile_species("Li")
    .with_spherical_sites(centres=centres, radii=2.0)
    .build())
```

## Builder Methods Reference

### Core Configuration Methods

#### `with_structure(structure)`
Sets the structure that defines atom indices for the analysis.

This structure serves several purposes:
- Identifies which atom indices correspond to your mobile species
- Provides atom positions for site definition (when using coordination-based sites)
- Establishes the indexing scheme that will be used throughout the analysis

**Important**: This structure doesn't need to be one that you'll analyse later. Common approaches include:
- Using the first frame from your MD simulation
- Using an idealised structure with atoms at crystallographic positions (often better for site definition)

**Parameters:**
- `structure`: A pymatgen `Structure` object

**Example:**
```python
# Using an idealised structure for cleaner site definition
ideal_structure = Structure.from_file("ideal_structure.cif")
builder.with_structure(ideal_structure)

# Or using the first frame from an MD simulation
first_frame = structures[0]
builder.with_structure(first_frame)
```

#### `with_mobile_species(species)`
Defines which species to track during the analysis.

The builder uses the structure to identify which atom indices correspond to these species.

**Parameters:**
- `species`: Either a single species string (e.g., "Li") or a list of species strings (e.g., ["Li", "Na"])

**Examples:**
```python
# Track a single species
builder.with_mobile_species("Li")

# Track multiple species
builder.with_mobile_species(["Li", "Na"])
```

### Site Definition Methods

You must define sites using one or more of these methods, but all sites must be of the same type. You can call the same method multiple times to create multiple groups of sites:

#### `with_spherical_sites(centres, radii, labels=None)`
Defines spherical sites with specified centres and radii.

For spherical sites, structural disorder in the builder's structure is less important since sites are defined by fixed centre positions rather than atom coordinates.

**Parameters:**
- `centres`: List of fractional coordinate centres
- `radii`: Either a single radius (float) to use for all sites, or a list of radii (one per centre) in Ångstroms
- `labels`: Optional single label (str) to use for all sites, list of labels (one per centre), or None

**Examples:**
```python
# Single radius for all sites
builder.with_spherical_sites(
    centres=[[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]],
    radii=1.5,  # Same 1.5 Å radius for both sites
    labels="interstitial"  # Same label for all sites
)

# Different radii for each site
builder.with_spherical_sites(
    centres=[[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]],
    radii=[2.0, 1.5],  # Different radii
    labels=["octahedral", "tetrahedral"]  # Different labels
)
```

#### `with_voronoi_sites(centres, labels=None)`
Defines Voronoi sites with specified centres.

Like spherical sites, Voronoi sites use fixed centre positions, so structural disorder in the builder's structure has minimal impact.

**Parameters:**
- `centres`: List of fractional coordinate centres
- `labels`: Optional single label (str) to use for all sites, list of labels (one per centre), or None

**Example:**
```python
builder.with_voronoi_sites(
    centres=[[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]],
    labels=["site_A", "site_B"]
)
```

#### `with_polyhedral_sites(centre_species, vertex_species, cutoff, n_vertices, label=None, use_reference_centers=True)`
Defines polyhedral sites using coordination environments.

This method benefits from using an idealised structure in the builder, as regular coordination environments are easier to identify and define. However, the ReferenceBasedSites workflow (which this uses internally) can handle some degree of structural distortion.

**Parameters:**
- `centre_species`: Species at the centre of coordination environments
- `vertex_species`: Species at vertices of coordination environments
- `cutoff`: Distance cutoff for coordination environment
- `n_vertices`: Number of vertices per environment
- `label`: Optional label for all sites
- `use_reference_centers`: Whether to give each site a reference centre, the position of its central atom, and unwrap its vertex coordinates to their periodic images nearest it (default: `True`). Deprecated: `False`, which creates sites without reference centres that use spread-based detection, issues a `FutureWarning` and will be removed in version 2.0

**Example:**
```python
builder.with_reference_structure(reference_structure)
       .with_polyhedral_sites(
           centre_species="Li",
           vertex_species="O",
           cutoff=2.5,
           n_vertices=4,
           label="tetrahedral"
       )
```

For detailed explanations of periodic boundary condition handling, see {doc}`../concepts/pbc_handling`.

#### `with_dynamic_voronoi_sites(centre_species, reference_species, cutoff, n_reference, label=None, use_reference_centers=True)`
Defines dynamic Voronoi sites using reference atom positions.

**Parameters:**
- `centre_species`: Species at the centre of coordination environments
- `reference_species`: Species of reference atoms for dynamic centres
- `cutoff`: Distance cutoff for finding reference atoms
- `n_reference`: Number of reference atoms per site
- `label`: Optional label for all sites
- `use_reference_centers`: Whether to give each site a reference centre, the position of its central atom, and unwrap its reference atoms to their periodic images nearest it (default: `True`). Deprecated: `False`, which creates sites without reference centres that use spread-based detection, issues a `FutureWarning` and will be removed in version 2.0

**Example:**
```python
builder.with_reference_structure(reference_structure)
       .with_dynamic_voronoi_sites(
           centre_species="Li",
           reference_species="O",
           cutoff=3.0,
           n_reference=6,
           label="dynamic_octahedral"
       )
```

For detailed explanations of periodic boundary condition handling, see {doc}`../concepts/pbc_handling`.

### Advanced Configuration Methods

#### `with_reference_structure(reference_structure)`
Sets a reference structure for polyhedral and dynamic Voronoi sites.

**Parameters:**
- `reference_structure`: A pymatgen `Structure` object representing the ideal reference structure

**Example:**
```python
builder.with_reference_structure(reference_structure)
```

#### `with_structure_alignment(align=True, align_species=None)`
Controls structure alignment between reference and target structures.

**Note**: Structure alignment is **enabled by default** when using polyhedral or dynamic Voronoi sites, even if this method is not explicitly called. To disable alignment, you must call this method with `align=False`.

Alignment finds the translation that superimposes the reference on the target, whatever the offset between their origins. It tries the translations that put a reference atom of one alignment species on one chosen target atom of that species, one from each set of translations related by a translational symmetry of the reference's alignment atoms, screens them on a sample of atoms, and refines those that pass, best fit first, until one superimposes the structures. Translations that differ by such a symmetry fit equally well, and any one of them may be returned; they differ only in which index each site receives (the reference workflow guide shows how to keep indices consistent across trajectories). If no translation superimposes the structures, it raises `ValueError`; see "Alignment Errors" in the reference workflow guide. The search is deterministic. The builder aligns once per build, and every `with_polyhedral_sites` and `with_dynamic_voronoi_sites` definition in that build uses the same alignment.

**Parameters:**
- `align`: Whether to perform alignment (default: `True`)
- `align_species`: Species to use for alignment (default: `None`)
  - If `None`, mapping species will be used if specified, otherwise all species, and the two structures must then have the same composition
  - Can be a single species string (e.g., `"O"`) or a list of species (e.g., `["O", "Ti"]`)
  - Use species whose atoms stay on their sites, typically framework atoms; this also avoids issues with different mobile ion counts

The `align_metric`, `align_algorithm`, `align_minimizer_options` and `align_tolerance` parameters are deprecated: they have no effect, issue a `FutureWarning` and will be removed in version 2.0. `align_metric='max_dist'` raises `ValueError`.

**Examples:**
```python
# Use default alignment (enabled, all species)
builder.with_reference_structure(reference)
       .with_polyhedral_sites(...)

# Specify alignment species explicitly
builder.with_structure_alignment(align_species=["O", "Ti"])
       .with_polyhedral_sites(...)

# Disable alignment
builder.with_structure_alignment(align=False)
       .with_polyhedral_sites(...)
```

#### `with_site_mapping(mapping_species)`
Sets species to use for mapping sites between reference and target structures.

Every `with_polyhedral_sites` and `with_dynamic_voronoi_sites` definition in a build uses the same reference-to-target mapping; a conflict raises `ValueError` ("1:1 mapping violation", see [Mapping Conflicts](reference_workflow.md#mapping-conflicts)).

**Parameters:**
- `mapping_species`: Species to use for mapping (string or list of strings)

**Example:**
```python
builder.with_site_mapping(mapping_species=["O", "Ti"])
```

#### `with_min_atom_distance(distance)`
Sets the minimum allowed distance between same-species atoms in the reference structure.

When `build()` is called with a reference structure, the builder checks that no two atoms of the same species are closer than this threshold. This catches a common mistake where an atom coordinate sits on a general Wyckoff position instead of the correct special position, which produces pairs of atoms very close together and results in duplicate coordination environments.

This check runs whenever a reference structure is set, regardless of site type. Set to 0 to disable the check.

**Parameters:**
- `distance`: Minimum distance in the same units as the lattice parameters. Must be non-negative. Default is 0.5.

**Examples:**
```python
# Tighten the threshold
builder.with_min_atom_distance(1.0)

# Disable the check entirely
builder.with_min_atom_distance(0)
```

#### `with_commitment(radius=1.0)`
Turns on spatial commitment. An atom moves to a new site only once it is in that site and within the commitment radius of its centre, and stays committed to its previous site until then. See the [commitment guide](commitment.md).

**Parameters:**
- `radius`: Commitment radius in Å, either one value for every site or a dict mapping site labels to radii. Must be positive. Default is 1.0.

**Examples:**
```python
# One radius for every site
builder.with_commitment(radius=0.8)

# A radius per site label
builder.with_commitment(radius={"tet": 0.6, "oct": 1.0})
```

#### `with_existing_sites(sites)`
Uses pre-existing site objects instead of creating new ones. The built trajectory stores reset copies of these sites, leaving the caller's objects unchanged so the same sites can be safely reused across analyses.

**Parameters:**
- `sites`: List of site objects

#### `with_existing_atoms(atoms)`
*Deprecated (will be removed in version 2.0):* uses pre-existing atom objects instead of creating new ones, issuing a `FutureWarning`. Use `with_mobile_species()`, or `Trajectory(sites=..., atoms=...)` to track a specific subset of atoms.

**Parameters:**
- `atoms`: List of atom objects

## Common Patterns

### Multiple Site Groups of the Same Type

You can define multiple groups of sites by calling the same site definition method multiple times:

```python
# Create a trajectory with multiple groups of spherical sites
builder = TrajectoryBuilder()
builder.with_structure(structure)
       .with_mobile_species("Li")
       .with_spherical_sites(
           centres=[[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]],
           radii=2.0,
           labels="octahedral"
       )
       .with_spherical_sites(
           centres=[[0.25, 0.25, 0.25], [0.75, 0.75, 0.75]],
           radii=1.5,
           labels="tetrahedral"
       )

trajectory = builder.build()  # Creates 4 spherical sites in total
```

### Simple Analysis with Spherical Sites

```python
# Using an idealised structure to define sites
ideal_structure = Structure.from_file("ideal_structure.cif")

trajectory = (TrajectoryBuilder()
    .with_structure(ideal_structure)
    .with_mobile_species("Li")
    .with_spherical_sites(
        centres=[[0.5, 0.5, 0.5], [0.25, 0.25, 0.25]],
        radii=2.0,  # Same radius for all sites
        labels="interstitial"  # Same label for all sites
    )
    .build())
```

### Coordination-Based Sites with Idealised Structure

```python
# Using an idealised structure for cleaner coordination environments
ideal_structure = Structure.from_file("ideal_LiCoO2.cif")

trajectory = (TrajectoryBuilder()
    .with_structure(ideal_structure)
    .with_reference_structure(reference_structure)
    .with_mobile_species("Li")
    .with_structure_alignment(align=True, align_species=["O"])
    .with_polyhedral_sites(
        centre_species="Li",
        vertex_species="O",
        cutoff=2.5,
        n_vertices=6,
        label="octahedral"
    )
    .build())
```

### Using MD Frame as Structure

```python
# Using first MD frame when site positions are well-defined
first_frame = xdatcar.structures[0]

trajectory = (TrajectoryBuilder()
    .with_structure(first_frame)
    .with_mobile_species(["Li", "Na"])
    .with_voronoi_sites(
        centres=site_centres,
        labels=site_labels
    )
    .build())
```

## Understanding the Structure Parameter

The structure you provide to the builder serves as a reference for:

1. **Atom indexing**: Determines which indices correspond to your mobile species
2. **Site definition**: Provides atom positions when sites are defined from coordination environments

### Common Approaches

#### Using an Idealised Structure
Often the best approach for defining sites, especially coordination-based ones:
```python
# Atoms at ideal crystallographic positions
ideal_structure = Structure.from_file("ideal_structure.cif")
builder.with_structure(ideal_structure)
```

**Advantages:**
- Regular coordination environments are easier to identify
- Site definitions are more consistent
- Works well with polyhedral sites

#### Using an MD Frame
Useful when the structure is already well-ordered:
```python
# First frame from MD simulation
md_structure = xdatcar.structures[0]
builder.with_structure(md_structure)
```

**Advantages:**
- Direct correspondence with simulation data
- No need for separate ideal structure
- Works well for simple site definitions

### Impact on Different Site Types

- **Spherical/Voronoi sites**: Structural disorder has minimal impact since sites use fixed centres
- **Polyhedral sites**: Benefit from idealised structures with regular coordination
- **Dynamic Voronoi sites**: Can adapt to some structural variation

## Factory Functions

For convenience, the package provides factory functions that wrap common builder patterns:

### `create_trajectory_with_spherical_sites()`
```python
from site_analysis import create_trajectory_with_spherical_sites

trajectory = create_trajectory_with_spherical_sites(
    structure=structure,
    mobile_species="Li",
    centres=[[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]],
    radii=2.0,  # Single radius for all sites
    labels="octahedral"  # Single label for all sites
)
```

### `create_trajectory_with_polyhedral_sites()`
```python
from site_analysis import create_trajectory_with_polyhedral_sites

trajectory = create_trajectory_with_polyhedral_sites(
    structure=ideal_structure,
    reference_structure=reference_structure,
    mobile_species="Li",
    centre_species="Li",
    vertex_species="O",
    cutoff=2.5,
    n_vertices=4,
    label="tetrahedral",
    align=True,
    align_species=["O"]
)
```

### `create_trajectory_with_voronoi_sites()`
```python
from site_analysis import create_trajectory_with_voronoi_sites

trajectory = create_trajectory_with_voronoi_sites(
    structure=structure,
    mobile_species="Li",
    centres=[[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]],
    labels=["site_A", "site_B"]
)
```

### `create_trajectory_with_dynamic_voronoi_sites()`
```python
from site_analysis import create_trajectory_with_dynamic_voronoi_sites

trajectory = create_trajectory_with_dynamic_voronoi_sites(
    structure=target_structure,
    reference_structure=reference_structure,
    mobile_species="Li",
    centre_species="Li",
    reference_species="O",
    cutoff=3.0,
    n_reference=6,
    label="dynamic_octahedral",
    align=True,
    align_species=["O"]
)
```

## Best Practices

1. **Choose appropriate structure**: Use idealised structures for coordination-based sites
2. **Build in logical order**: Structure → mobile species → (reference structure) → sites
3. **Match structure to site type**: Consider how structural disorder affects your chosen site type
4. **Validate before building**: The builder validates at build time, so check error messages carefully

## Error Handling

The builder validates your configuration when you call `build()`. Common errors include:

```python
# Missing required components
builder = TrajectoryBuilder().with_structure(structure)
# Forgot the mobile species and the sites
trajectory = builder.build()
# ValueError: Site type must be defined using one of the with_*_sites methods

# Mixing different site types
builder = (TrajectoryBuilder()
    .with_structure(structure)
    .with_mobile_species("Li")
    .with_spherical_sites(centres=centres1, radii=1.5)
    .with_voronoi_sites(centres=centres2))  # Error at build: can't mix site types
trajectory = builder.build()
# TypeError: A Trajectory cannot be initialised with mixed Site types:
# SphericalSite, VoronoiSite

# Missing reference structure
builder = (TrajectoryBuilder()
    .with_structure(structure)
    .with_mobile_species("Li")
    .with_polyhedral_sites(
        centre_species="Li", vertex_species="O", cutoff=3.0, n_vertices=4))
# Without with_reference_structure()
trajectory = builder.build()
# ValueError: Both structure and reference_structure must be set for
# polyhedral and dynamic Voronoi sites

# A polyhedral site (from with_existing_sites) with a vertex index
# that is not an atom of the structure, here one with 96 atoms
from site_analysis.polyhedral_site import PolyhedralSite

builder = (TrajectoryBuilder()
    .with_structure(structure)
    .with_mobile_species("Li")
    .with_existing_sites([PolyhedralSite(vertex_indices=[0, 1, 2, 96],
                                         reference_center=[0.5, 0.5, 0.5])]))
trajectory = builder.build()
# ValueError: Site 0 has vertex index 96, but the structure has 96 atoms
```

In the last example the site's index is the one it was given when it was created.

### Reference Structure Validation

When a reference structure is set, `build()` checks for two problems that can produce incorrect site definitions:

**Close same-species atoms**: If any pair of atoms of the same species are closer than `min_atom_distance` (default 0.5), the build fails with a `ValueError`. This typically means an atom coordinate is on a general Wyckoff position instead of the correct special position, producing near-duplicate atoms in the same coordination environment.

```python
# This will raise ValueError because the Mg coordinate is on a
# general position (96i), producing Mg pairs ~0.14 apart
builder.with_reference_structure(bad_reference)
       .with_polyhedral_sites(...)
trajectory = builder.build()
# ValueError: Reference structure has Mg atoms at indices 42 and 43
# that are only 0.140 apart (threshold: 0.5). ...

# To disable this check (e.g. if close atoms are intentional):
builder.with_min_atom_distance(0)
```

**Duplicate sites**: After generating sites, the builder checks that no two sites are duplicates. Duplicates indicate that the reference structure has multiple atoms inside the same coordination environment.

When every site is polyhedral and every vertex atom of every site was mapped from the reference structure by a `with_polyhedral_sites` definition, the builder finds duplicates by position. Two sites with the same vertex atoms under one lattice translation raise a `ValueError` that they coincide, and a site all of whose vertex atoms are vertices of another site under one lattice translation raises a `ValueError` that it lies inside that site. Sites with the same vertex atoms in different periodic images (for example cubes in a cell two sites wide) are distinct.

```python
# Even with the distance check disabled, duplicate sites are caught
builder = (builder.with_min_atom_distance(0)
           .with_polyhedral_sites(...))
trajectory = builder.build()
# ValueError: Sites 0 and 1 coincide: they have the same vertex atoms
# at the same positions. This typically means the reference structure
# has multiple atoms inside the same coordination environment, or that
# the site definitions (for example the cutoff or n_vertices) give
# interpenetrating coordination environments.

# ValueError: Site 2 lies inside site 0: all its vertex atoms are
# vertices of site 0. This typically means the reference structure
# has multiple atoms inside the same coordination environment, or that
# the site definitions (for example the cutoff or n_vertices) give
# interpenetrating coordination environments.
```

Finding the shared faces from the reference geometry (see [Shared Faces and Adjacency](polyhedral_sites.md#shared-faces-and-adjacency)) also raises a `ValueError`, with the same explanation appended, for shared atoms that cannot be triangulated identically on both sites (`cannot be triangulated identically`, naming the sites that share them). It raises a `RuntimeError` for a site whose reference vertices are degenerate or whose triangles do not enclose its centre.

For dynamic Voronoi sites, and for polyhedral sites whenever the position-based check does not apply, the builder instead checks that no two sites share the same `reference_indices` (dynamic Voronoi) or `vertex_indices` (polyhedral). The position-based check is used only when every site is polyhedral and every vertex atom of every site was mapped from the reference structure by a `with_polyhedral_sites` definition; if any site has a vertex atom that was not (for example, sites added with `with_existing_sites`), the vertex-index check is used for all polyhedral sites:

```python
# ValueError: Duplicate sites: site 0 and site 1 share the same
# vertex_indices [3, 7, 12, 15]. ...
```
