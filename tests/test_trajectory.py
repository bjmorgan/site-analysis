import unittest
from collections import Counter
import numpy as np
from pymatgen.core import Structure, Lattice

from site_analysis.trajectory import Trajectory
from site_analysis.polyhedral_site import PolyhedralSite
from site_analysis.spherical_site import SphericalSite
from site_analysis.voronoi_site import VoronoiSite
from site_analysis.dynamic_voronoi_site import DynamicVoronoiSite
from site_analysis.site_collection import SiteCollection
from site_analysis.polyhedral_site_collection import PolyhedralSiteCollection
from site_analysis.voronoi_site_collection import VoronoiSiteCollection
from site_analysis.spherical_site_collection import SphericalSiteCollection
from site_analysis.dynamic_voronoi_site_collection import DynamicVoronoiSiteCollection
from site_analysis.atom import Atom
from site_analysis.site import Site
from site_analysis.transition_events import TransitionEvents
from unittest.mock import Mock, patch, PropertyMock

import tempfile
import os
import json


class TrajectoryInitializationTestCase(unittest.TestCase):
    """Tests for Trajectory initialization with different site types."""

    def setUp(self):
        Site._newid = 0

    def test_initialisation_with_polyhedral_sites(self):
        sites = [PolyhedralSite(vertex_indices=[0, 1, 2, 3], reference_center=[0.5, 0.5, 0.5])]
        trajectory = Trajectory(atoms=[Atom(index=0)], sites=sites)
        self.assertIsInstance(trajectory.site_collection, PolyhedralSiteCollection)

    def test_initialisation_with_voronoi_sites(self):
        sites = [VoronoiSite(frac_coords=np.array([0.5, 0.5, 0.5]))]
        trajectory = Trajectory(atoms=[Atom(index=0)], sites=sites)
        self.assertIsInstance(trajectory.site_collection, VoronoiSiteCollection)

    def test_initialisation_with_spherical_sites(self):
        sites = [SphericalSite(frac_coords=np.array([0.5, 0.5, 0.5]), rcut=1.0)]
        trajectory = Trajectory(atoms=[Atom(index=0)], sites=sites)
        self.assertIsInstance(trajectory.site_collection, SphericalSiteCollection)

    def test_initialisation_with_dynamic_voronoi_sites(self):
        sites = [DynamicVoronoiSite(reference_indices=[0, 1], reference_center=[0.5, 0.5, 0.5])]
        trajectory = Trajectory(atoms=[Atom(index=0)], sites=sites)
        self.assertIsInstance(trajectory.site_collection, DynamicVoronoiSiteCollection)

    def test___len___returns_zero_for_empty_trajectory(self):
        sites = [SphericalSite(frac_coords=np.array([0.5, 0.5, 0.5]), rcut=1.0)]
        trajectory = Trajectory(atoms=[Atom(index=0)], sites=sites)
        self.assertEqual(len(trajectory), 0)

    def test___len___returns_number_of_timesteps(self):
        trajectory = Trajectory.__new__(Trajectory)
        trajectory.timesteps = ['foo', 'bar']
        self.assertEqual(len(trajectory), 2)

    def test_mixed_site_types_error_names_the_types_in_sorted_order(self):
        sites = [VoronoiSite(frac_coords=np.array([0.5, 0.5, 0.5])),
                 SphericalSite(frac_coords=np.array([0.5, 0.5, 0.5]), rcut=1.0)]
        with self.assertRaisesRegex(
                TypeError, "^A Trajectory cannot be initialised with mixed Site types: "
                           "SphericalSite, VoronoiSite$"):
            Trajectory(atoms=[Atom(index=0)], sites=sites)

    def test_site_types_with_the_same_name_are_mixed(self):
        subclass = type("VoronoiSite", (VoronoiSite,), {})
        sites = [VoronoiSite(frac_coords=np.array([0.5, 0.5, 0.5])),
                 subclass(frac_coords=np.array([0.5, 0.5, 0.5]))]
        with self.assertRaisesRegex(
                TypeError, "mixed Site types: VoronoiSite, VoronoiSite$"):
            Trajectory(atoms=[Atom(index=0)], sites=sites)

    def test_init_raises_type_error_if_passed_invalid_site_type(self):
        with self.assertRaises(TypeError):
            Trajectory(atoms=[Atom(index=0)], sites=["foo"])

    def test_init_resets_reused_atoms(self):
        """Copied atoms start afresh while the caller's atoms are left unchanged."""
        site = SphericalSite(frac_coords=np.array([0.5, 0.5, 0.5]), rcut=1.0)
        atom = Atom(index=0)
        atom.trajectory = [0, 0]
        atom.update_recent_site(0)
        atom.committed_site = 0
        trajectory = Trajectory(atoms=[atom], sites=[site])
        # Trajectory's copy is reset
        self.assertIsNot(trajectory.atoms[0], atom)
        self.assertEqual(trajectory.atoms[0].trajectory, [])
        self.assertIsNone(trajectory.atoms[0].most_recent_site)
        self.assertIsNone(trajectory.atoms[0].committed_site)
        # Caller's original atom is untouched
        self.assertEqual(atom.trajectory, [0, 0])
        self.assertEqual(atom.most_recent_site, 0)
        self.assertEqual(atom.committed_site, 0)

    def test_init_resets_reused_sites(self):
        """Copied sites start afresh while the caller's sites are left unchanged."""
        site = SphericalSite(frac_coords=np.array([0.5, 0.5, 0.5]), rcut=1.0)
        site.trajectory = [[0], [0]]
        site.contains_atoms = [0]
        site.transitions[1] += 2
        trajectory = Trajectory(atoms=[Atom(index=0)], sites=[site])
        # Trajectory's copy is reset
        self.assertIsNot(trajectory.sites[0], site)
        self.assertEqual(trajectory.sites[0].trajectory, [])
        self.assertEqual(trajectory.sites[0].contains_atoms, [])
        self.assertEqual(trajectory.sites[0].transitions, Counter())
        # Caller's original site is untouched
        self.assertEqual(site.trajectory, [[0], [0]])
        self.assertEqual(site.contains_atoms, [0])
        self.assertEqual(site.transitions, Counter({1: 2}))


class TrajectoryFunctionalityTestCase(unittest.TestCase):
    """Tests for Trajectory functionality using real pymatgen objects."""
    
    def setUp(self):
        """Set up test fixtures with simple objects."""
        # Reset Site._newid counter
        Site._newid = 0
        
        # Create simple lattice
        self.lattice = Lattice.cubic(5.0)
        
        # Create a structure with two atoms
        species = ["Na", "Na"]
        coords = [[0.1, 0.1, 0.1], [0.5, 0.5, 0.5]]
        self.structure = Structure(self.lattice, species, coords)
        
        # Create two slightly different structures for trajectory testing
        coords2 = [[0.11, 0.1, 0.1], [0.51, 0.5, 0.5]]
        self.structure2 = Structure(self.lattice, species, coords2)
        
        # Create atoms
        self.atom1 = Atom(index=0)
        self.atom2 = Atom(index=1)
        self.atoms = [self.atom1, self.atom2]
        
        # Create sites (spherical sites are simple to create)
        self.site1 = SphericalSite(frac_coords=np.array([0.1, 0.1, 0.1]), rcut=0.3, label="site1")
        self.site2 = SphericalSite(frac_coords=np.array([0.5, 0.5, 0.5]), rcut=0.3, label="site2")
        self.sites = [self.site1, self.site2]
        
        # Create trajectory object
        self.trajectory = Trajectory(sites=self.sites, atoms=self.atoms)
    
    def test_initialization(self):
        """Test that Trajectory initializes correctly with copied sites and atoms."""
        # Check that copies of sites and atoms were stored
        self.assertEqual(len(self.trajectory.sites), len(self.sites))
        self.assertEqual(len(self.trajectory.atoms), len(self.atoms))
        self.assertEqual([s.index for s in self.trajectory.sites], [s.index for s in self.sites])
        self.assertEqual([a.index for a in self.trajectory.atoms], [a.index for a in self.atoms])
        for traj_site, orig_site in zip(self.trajectory.sites, self.sites):
            self.assertIsNot(traj_site, orig_site)
        for traj_atom, orig_atom in zip(self.trajectory.atoms, self.atoms):
            self.assertIsNot(traj_atom, orig_atom)
        
        # Check initial state
        self.assertEqual(len(self.trajectory.timesteps), 0)
        
        # Check lookup dictionaries
        self.assertEqual(self.trajectory.atom_lookup[0], 0)  # atom with index 0 is at position 0
        self.assertEqual(self.trajectory.atom_lookup[1], 1)  # atom with index 1 is at position 1
        self.assertEqual(self.trajectory.site_lookup[self.site1.index], 0)
        self.assertEqual(self.trajectory.site_lookup[self.site2.index], 1)

    def test_sites_are_the_site_collection_sites(self):
        """Changing the caller's list of sites afterwards does not change the trajectory's sites."""
        self.sites.append(SphericalSite(frac_coords=np.array([0.9, 0.9, 0.9]), rcut=0.3))
        self.assertEqual([s.index for s in self.trajectory.sites], [self.site1.index, self.site2.index])
        self.assertIs(self.trajectory.sites, self.trajectory.site_collection.sites)

    def test_atom_by_index(self):
        """Test retrieving an atom by index."""
        self.assertIs(self.trajectory.atom_by_index(0), self.trajectory.atoms[0])
        self.assertIs(self.trajectory.atom_by_index(1), self.trajectory.atoms[1])
    
    def test_site_by_index(self):
        """Test retrieving a site by index."""
        self.assertIs(self.trajectory.site_by_index(self.site1.index), self.trajectory.sites[0])
        self.assertIs(self.trajectory.site_by_index(self.site2.index), self.trajectory.sites[1])
    
    def test_analyse_structure_delegates_to_site_collection(self):
        """Test that analyse_structure delegates to site_collection.analyse_structure."""
        # Create minimal real sites (required for Trajectory initialization)
        from site_analysis.spherical_site import SphericalSite
        import numpy as np
        
        real_sites = [SphericalSite(frac_coords=np.array([0.5, 0.5, 0.5]), rcut=1.0)]
        
        # Create mock atoms with required attributes
        mock_atom1 = Mock(spec=Atom)
        mock_atom1.index = 0
        mock_atom2 = Mock(spec=Atom) 
        mock_atom2.index = 1
        mock_atoms = [mock_atom1, mock_atom2]
        
        mock_structure = Mock(spec=Structure)
        
        # Create trajectory (this will create a real site_collection)
        trajectory = Trajectory(sites=real_sites, atoms=mock_atoms)
        
        # Mock the site_collection that was created
        trajectory.site_collection = Mock()
        
        # Call the method
        trajectory.analyse_structure(mock_structure)
        
        # Verify it delegates correctly with the trajectory's copied atoms
        trajectory.site_collection.analyse_structure.assert_called_once_with(trajectory.atoms, mock_structure)
    
    def test_append_timestep(self):
        """Test that append_timestep correctly adds a timestep."""
        traj_atom1, traj_atom2 = self.trajectory.atoms
        traj_site1, traj_site2 = self.trajectory.sites

        # Pre-assign atoms to sites for simplicity
        traj_atom1.in_site = traj_site1.index
        traj_atom2.in_site = traj_site2.index
        traj_site1.contains_atoms = [0]
        traj_site2.contains_atoms = [1]
        
        # Append a timestep
        self.trajectory.append_timestep(self.structure, t=42)
        
        # Check timestep was recorded
        self.assertEqual(len(self.trajectory.timesteps), 1)
        self.assertEqual(self.trajectory.timesteps[0], 42)
        
        # Check atom trajectories were updated
        self.assertEqual(len(traj_atom1.trajectory), 1)
        self.assertEqual(traj_atom1.trajectory[0], traj_site1.index)
        
        self.assertEqual(len(traj_atom2.trajectory), 1)
        self.assertEqual(traj_atom2.trajectory[0], traj_site2.index)
        
        # Check site trajectories were updated
        self.assertEqual(len(traj_site1.trajectory), 1)
        self.assertEqual(traj_site1.trajectory[0], [0])  # Contains atom 0
        
        self.assertEqual(len(traj_site2.trajectory), 1)
        self.assertEqual(traj_site2.trajectory[0], [1])  # Contains atom 1
    
    def test_append_timestep_with_t_zero(self):
        """Test that append_timestep records timestep t=0."""
        self.trajectory.append_timestep(self.structure, t=0)
        self.assertEqual(self.trajectory.timesteps, [0])

    def test_reset(self):
        """Test that reset correctly clears the trajectory."""
        # Setup with a timestep
        self.test_append_timestep()  # Reuse the previous test
        
        # Reset the trajectory
        self.trajectory.reset()
        
        # Check timesteps are cleared
        self.assertEqual(len(self.trajectory.timesteps), 0)
        
        traj_atom1, traj_atom2 = self.trajectory.atoms
        traj_site1, traj_site2 = self.trajectory.sites

        # Check atoms are reset
        self.assertIsNone(traj_atom1.in_site)
        self.assertIsNone(traj_atom2.in_site)
        self.assertEqual(len(traj_atom1.trajectory), 0)
        self.assertEqual(len(traj_atom2.trajectory), 0)
        self.assertIsNone(traj_atom1.most_recent_site)
        self.assertIsNone(traj_atom2.most_recent_site)
        
        # Check sites are reset
        self.assertEqual(len(traj_site1.contains_atoms), 0)
        self.assertEqual(len(traj_site2.contains_atoms), 0)
        self.assertEqual(len(traj_site1.trajectory), 0)
        self.assertEqual(len(traj_site2.trajectory), 0)
    
    def test_trajectory_from_structures(self):
        """Test generating a trajectory from a list of structures."""
        # Create list of structures
        structures = [self.structure, self.structure2]
        
        # Generate trajectory
        self.trajectory.trajectory_from_structures(structures)
        
        # Check two timesteps were recorded
        self.assertEqual(len(self.trajectory.timesteps), 2)
        self.assertEqual(self.trajectory.timesteps, [1, 2])  # Should be 1-indexed
        
        # Check atom trajectories length
        self.assertEqual(len(self.trajectory.atoms[0].trajectory), 2)
        self.assertEqual(len(self.trajectory.atoms[1].trajectory), 2)
        
        # Check site trajectories length
        self.assertEqual(len(self.trajectory.sites[0].trajectory), 2)
        self.assertEqual(len(self.trajectory.sites[1].trajectory), 2)
    
    def test_geometric_sites_property(self):
        """Test the geometric_sites property."""
        # Assign atoms to sites
        self.trajectory.atoms[0].in_site = self.site1.index
        self.trajectory.atoms[1].in_site = self.site2.index
        
        # Check the property
        geometric_sites = self.trajectory.geometric_sites
        self.assertEqual(len(geometric_sites), 2)
        self.assertEqual(geometric_sites[0], self.site1.index)
        self.assertEqual(geometric_sites[1], self.site2.index)

    def test_atom_sites_is_deprecated(self):
        """atom_sites warns and gives the geometric sites without commitment."""
        self.trajectory.atoms[0].in_site = self.site1.index
        self.trajectory.atoms[1].in_site = None
        with self.assertWarns(FutureWarning):
            atom_sites = self.trajectory.atom_sites
        self.assertEqual(atom_sites, self.trajectory.geometric_sites)
    
    def test_site_occupations_property(self):
        """Test the site_occupations property."""
        # Assign atoms to sites
        self.trajectory.sites[0].contains_atoms = [0]
        self.trajectory.sites[1].contains_atoms = [1]
        
        # Check the property
        occupations = self.trajectory.site_occupations
        self.assertEqual(len(occupations), 2)
        self.assertEqual(occupations[0], [0])  # site1 contains atom0
        self.assertEqual(occupations[1], [1])  # site2 contains atom1
    
    def test_trajectory_properties(self):
        """Test atoms_trajectory and sites_trajectory properties."""
        # Setup with two timesteps
        self.trajectory.atoms[0].trajectory = [self.site1.index, self.site1.index]
        self.trajectory.atoms[1].trajectory = [self.site2.index, self.site2.index]
        
        self.trajectory.sites[0].trajectory = [[0], [0]]
        self.trajectory.sites[1].trajectory = [[1], [1]]
        
        # Check atoms_trajectory
        at = self.trajectory.atoms_trajectory
        self.assertEqual(len(at), 2)  # 2 timesteps
        self.assertEqual(at[0], [self.site1.index, self.site2.index])  # First timestep
        self.assertEqual(at[1], [self.site1.index, self.site2.index])  # Second timestep
        
        # Check sites_trajectory
        st = self.trajectory.sites_trajectory
        self.assertEqual(len(st), 2)  # 2 timesteps
        self.assertEqual(st[0], [[0], [1]])  # First timestep
        self.assertEqual(st[1], [[0], [1]])  # Second timestep
        
        # Check shortcuts
        self.assertEqual(self.trajectory.at, at)
        self.assertEqual(self.trajectory.st, st)
    
    def test_site_coordination_numbers(self):
        """Test the site_coordination_numbers method."""
        # Use patch to mock the coordination_number property
        with patch.object(SphericalSite, 'coordination_number', 
                         new_callable=PropertyMock) as mock_coord_number:
            # Configure the mock to return different values for different sites
            mock_coord_number.side_effect = [4, 6]
            
            # Get coordination numbers
            coordination = self.trajectory.site_coordination_numbers()
            
            # Check the counter
            self.assertEqual(coordination[4], 1)  # 1 site with coordination 4
            self.assertEqual(coordination[6], 1)  # 1 site with coordination 6
    
    def test_site_labels(self):
        """Test the site_labels method."""
        # Sites already have labels from setUp
        labels = self.trajectory.site_labels()
        
        self.assertEqual(len(labels), 2)
        self.assertEqual(labels[0], "site1")
        self.assertEqual(labels[1], "site2")
        
    def test_assign_site_occupations(self):
        """Test that assign_site_occupations extracts lattice_matrix and delegates."""
        self.trajectory.site_collection = Mock()

        self.trajectory.assign_site_occupations(self.structure)

        self.trajectory.site_collection.assign_site_occupations.assert_called_once()
        args = self.trajectory.site_collection.assign_site_occupations.call_args[0]
        self.assertIs(args[0], self.trajectory.atoms)
        np.testing.assert_array_equal(args[1], self.structure.lattice.matrix)
    
    def test_trajectory_from_structures_with_progress(self):
        """Test trajectory_from_structures wraps iterator with tqdm."""
        structures = [self.structure, self.structure2]

        with patch.object(self.trajectory, 'append_timestep') as mock_append, \
             patch('site_analysis.trajectory.tqdm') as mock_tqdm:
            mock_tqdm.return_value = enumerate(structures, 1)

            self.trajectory.trajectory_from_structures(structures, progress=True)

            mock_tqdm.assert_called_once()
            _, kwargs = mock_tqdm.call_args
            self.assertEqual(kwargs['total'], 2)
            self.assertEqual(mock_append.call_count, 2)

    def test_init_with_empty_sites(self):
        """Test that Trajectory raises ValueError with empty sites list."""
        with self.assertRaises(ValueError) as context:
            Trajectory(sites=[], atoms=[Atom(index=0)])

        self.assertIn("empty sites list", str(context.exception))

    def test_init_with_empty_atoms(self):
        """Test that Trajectory raises ValueError with empty atoms list."""
        sites = [SphericalSite(frac_coords=np.array([0.5, 0.5, 0.5]), rcut=1.0)]

        with self.assertRaises(ValueError) as context:
            Trajectory(sites=sites, atoms=[])

        self.assertIn("empty atoms list", str(context.exception))
        
    def test_site_summaries_default(self):
        """Test that site_summaries delegates to site_collection."""
        # Create real sites
        sites = [
            SphericalSite(frac_coords=np.array([0.0, 0.0, 0.0]), rcut=1.0),
            SphericalSite(frac_coords=np.array([0.5, 0.5, 0.5]), rcut=1.0)
        ]
        mock_atoms = [Mock(spec=Atom, index=0)]
        
        # Create trajectory
        trajectory = Trajectory(sites=sites, atoms=mock_atoms)
        
        # Replace site_collection with mock
        trajectory.site_collection = Mock(spec=SiteCollection)
        trajectory.site_collection.summaries.return_value = [
            {'index': 0, 'site_type': 'SphericalSite'},
            {'index': 1, 'site_type': 'SphericalSite'}
        ]
        
        result = trajectory.site_summaries()
        
        # Should delegate to site_collection
        trajectory.site_collection.summaries.assert_called_once_with(metrics=None)
        
        # Should return the same result
        self.assertEqual(result, [
            {'index': 0, 'site_type': 'SphericalSite'},
            {'index': 1, 'site_type': 'SphericalSite'}
        ])
    
    def test_site_summaries_with_metrics(self):
        """Test that site_summaries passes metrics to site_collection."""
        # Create real site
        sites = [SphericalSite(frac_coords=np.array([0.0, 0.0, 0.0]), rcut=1.0)]
        mock_atoms = [Mock(spec=Atom, index=0)]
        
        # Create trajectory
        trajectory = Trajectory(sites=sites, atoms=mock_atoms)
        
        # Replace site_collection with mock
        trajectory.site_collection = Mock(spec=SiteCollection)
        trajectory.site_collection.summaries.return_value = [
            {'index': 0},
            {'index': 1}
        ]
        
        result = trajectory.site_summaries(metrics=['index'])
        
        # Should pass metrics through
        trajectory.site_collection.summaries.assert_called_once_with(metrics=['index'])
        
        # Should return the same result
        self.assertEqual(result, [{'index': 0}, {'index': 1}])
        
    def test_write_site_summaries_default(self):
        """Test that write_site_summaries writes summaries to JSON file."""
        # Create trajectory
        sites = [SphericalSite(frac_coords=np.array([0.0, 0.0, 0.0]), rcut=1.0)]
        mock_atoms = [Mock(spec=Atom, index=0)]
        trajectory = Trajectory(sites=sites, atoms=mock_atoms)
        
        # Mock site_summaries to return known data
        expected_data = [{'index': 0, 'site_type': 'SphericalSite'}]
        trajectory.site_summaries = Mock(return_value=expected_data)
        
        # Mock file operations
        mock_file = Mock()
        mock_file.__enter__ = Mock(return_value=mock_file)
        mock_file.__exit__ = Mock(return_value=None)
        
        with patch('builtins.open', return_value=mock_file) as mock_open:
            with patch('json.dump') as mock_json_dump:
                trajectory.write_site_summaries('output.json')
                
                # Should call site_summaries with default metrics
                trajectory.site_summaries.assert_called_once_with(metrics=None)
                
                # Should open file for writing
                mock_open.assert_called_once_with('output.json', 'w')
                
                # Should dump data to file with nice formatting
                mock_json_dump.assert_called_once_with(expected_data, mock_file, indent=2)
    
    def test_write_site_summaries_with_metrics(self):
        """Test that write_site_summaries passes metrics parameter."""
        # Create trajectory
        sites = [SphericalSite(frac_coords=np.array([0.0, 0.0, 0.0]), rcut=1.0)]
        mock_atoms = [Mock(spec=Atom, index=0)]
        trajectory = Trajectory(sites=sites, atoms=mock_atoms)
        
        # Mock site_summaries
        expected_data = [{'index': 0}]
        trajectory.site_summaries = Mock(return_value=expected_data)
        
        # Mock file operations
        mock_file = Mock()
        mock_file.__enter__ = Mock(return_value=mock_file)
        mock_file.__exit__ = Mock(return_value=None)
        
        with patch('builtins.open', return_value=mock_file) as mock_open:
            with patch('json.dump') as mock_json_dump:
                trajectory.write_site_summaries('output.json', metrics=['index'])
                
                # Should pass metrics to site_summaries
                trajectory.site_summaries.assert_called_once_with(metrics=['index'])
                
                # Should write to file
                mock_json_dump.assert_called_once_with(expected_data, mock_file, indent=2)
    
    def test_reset_clears_dynamic_voronoi_batch_caches(self):
        """trajectory.reset() should clear DynamicVoronoiSiteCollection group caches."""
        Site._newid = 0
        lattice = Lattice.cubic(10.0)
        # 4 reference atoms + 1 mobile atom
        coords = [[0.1, 0.1, 0.1], [0.2, 0.2, 0.2],
                  [0.7, 0.7, 0.7], [0.8, 0.8, 0.8],
                  [0.15, 0.15, 0.15]]
        structure = Structure(lattice, ["Na"] * 5, coords)

        site1 = DynamicVoronoiSite(reference_indices=[0, 1], reference_center=[0.15, 0.15, 0.15])
        site2 = DynamicVoronoiSite(reference_indices=[2, 3], reference_center=[0.75, 0.75, 0.75])
        atom = Atom(index=4)
        trajectory = Trajectory(sites=[site1, site2], atoms=[atom])

        trajectory.append_timestep(structure, t=1)
        self.assertTrue(trajectory.site_collection._centre_groups[0].initialised)
        self.assertIsNotNone(trajectory.sites[0]._centre_coords)
        self.assertIsNotNone(trajectory.sites[1]._centre_coords)

        trajectory.reset()
        self.assertFalse(trajectory.site_collection._centre_groups[0].initialised)
        self.assertIsNone(trajectory.sites[0]._centre_coords)
        self.assertIsNone(trajectory.sites[1]._centre_coords)

    def test_write_site_summaries_integration(self):
        """Integration test that actually writes a file."""
        
        # Create trajectory with real data
        Site.reset_index()  # Reset to get predictable indices
        sites = [
            SphericalSite(frac_coords=np.array([0.0, 0.0, 0.0]), rcut=1.0),
            SphericalSite(frac_coords=np.array([0.5, 0.5, 0.5]), rcut=1.0)
        ]
        mock_atoms = [Mock(spec=Atom, index=0)]
        trajectory = Trajectory(sites=sites, atoms=mock_atoms)
        
        # Write to temporary file
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
            temp_filename = f.name
        
        try:
            trajectory.write_site_summaries(temp_filename, metrics=['index', 'site_type'])
            
            # Read back and verify
            with open(temp_filename, 'r') as f:
                data = json.load(f)
            
            self.assertEqual(len(data), 2)
            self.assertEqual(data[0]['index'], 0)
            self.assertEqual(data[0]['site_type'], 'SphericalSite')
            self.assertEqual(data[1]['index'], 1)
            self.assertEqual(data[1]['site_type'], 'SphericalSite')
        finally:
            # Clean up
            os.unlink(temp_filename)


class TransitionCountsBySiteTestCase(unittest.TestCase):
    """Tests for Trajectory.transition_counts_by_site()."""

    def setUp(self):
        Site._newid = 0
        sites = [
            SphericalSite(frac_coords=np.array([0.0, 0.0, 0.0]), rcut=0.3, label="A"),
            SphericalSite(frac_coords=np.array([0.5, 0.5, 0.5]), rcut=0.3, label="B"),
            SphericalSite(frac_coords=np.array([0.5, 0.0, 0.5]), rcut=0.3),
        ]
        self.atoms = [Atom(index=0)]
        self.trajectory = Trajectory(sites=sites, atoms=self.atoms)
        self.site0, self.site1, self.site2 = self.trajectory.sites
        self.sites = self.trajectory.sites

    def test_all_sites_have_transitions(self):
        """Test correct counts with transitions on every site."""
        self.site0.transitions = Counter({1: 3, 2: 1})
        self.site1.transitions = Counter({0: 2})
        self.site2.transitions = Counter({0: 1, 1: 4})
        result = self.trajectory.transition_counts_by_site()
        self.assertEqual(result.to_dict(), {
            0: {0: 0, 1: 3, 2: 1},
            1: {0: 2, 1: 0, 2: 0},
            2: {0: 1, 1: 4, 2: 0},
        })

    def test_site_with_no_outgoing_transitions(self):
        """Test that a site with no transitions appears as a row of zeros."""
        self.site0.transitions = Counter({1: 5})
        # site1 and site2 have no transitions
        result = self.trajectory.transition_counts_by_site()
        np.testing.assert_array_equal(result.matrix[1], [0, 0, 0])
        np.testing.assert_array_equal(result.matrix[2], [0, 0, 0])

    def test_asymmetric_transitions(self):
        """Test that A->B and B->A are independent entries."""
        self.site0.transitions = Counter({1: 3})
        # site1 has no transition back to site0
        result = self.trajectory.transition_counts_by_site()
        self.assertEqual(result.get(0, 1), 3)
        self.assertEqual(result.get(1, 0), 0)

    def test_no_transitions_at_all(self):
        """Test all zeros when no transitions recorded."""
        result = self.trajectory.transition_counts_by_site()
        np.testing.assert_array_equal(result.matrix, np.zeros((3, 3)))

    def test_self_transitions_are_preserved_if_present(self):
        """Test that pre-populated self-transition keys are preserved.

        Note: Trajectory.append_timestep() does not record self-transitions,
        so these should not appear in normal trajectory data. This test
        verifies that transition_counts_by_site() faithfully reports whatever is
        present in site.transitions without filtering.
        """
        self.site0.transitions = Counter({0: 2, 1: 3})
        result = self.trajectory.transition_counts_by_site()
        self.assertEqual(result.get(0, 0), 2)
        self.assertEqual(result.get(0, 1), 3)

    def test_unknown_destination_index_raises(self):
        """Test that a transition to a non-existent site index raises ValueError."""
        self.site0.transitions = Counter({1: 3, 99: 5})
        with self.assertRaises(ValueError):
            self.trajectory.transition_counts_by_site()

    def test_single_site(self):
        """Test single-site trajectory produces 1x1 zero matrix."""
        Site._newid = 0
        site = SphericalSite(frac_coords=np.array([0.0, 0.0, 0.0]), rcut=0.3)
        trajectory = Trajectory(sites=[site], atoms=[Atom(index=0)])
        result = trajectory.transition_counts_by_site()
        self.assertEqual(result.to_dict(), {0: {0: 0}})


class TransitionCountsByLabelTestCase(unittest.TestCase):
    """Tests for Trajectory.transition_counts_by_label()."""

    def setUp(self):
        Site._newid = 0
        # Two sites labelled "A", one labelled "B", one unlabelled
        sites = [
            SphericalSite(frac_coords=np.array([0.0, 0.0, 0.0]), rcut=0.3, label="A"),
            SphericalSite(frac_coords=np.array([0.25, 0.25, 0.25]), rcut=0.3, label="A"),
            SphericalSite(frac_coords=np.array([0.5, 0.5, 0.5]), rcut=0.3, label="B"),
            SphericalSite(frac_coords=np.array([0.75, 0.75, 0.75]), rcut=0.3),
        ]
        self.atoms = [Atom(index=0)]
        self.trajectory = Trajectory(sites=sites, atoms=self.atoms)
        self.site0, self.site1, self.site2, self.site3 = self.trajectory.sites
        self.sites = self.trajectory.sites

    def test_basic_label_aggregation(self):
        """Test that transitions from sites sharing a label are summed."""
        # site0 (A) -> site2 (B): 3 hops
        self.site0.transitions = Counter({2: 3})
        # site1 (A) -> site2 (B): 2 hops
        self.site1.transitions = Counter({2: 2})
        # site2 (B) -> site0 (A): 1 hop
        self.site2.transitions = Counter({0: 1})
        result = self.trajectory.transition_counts_by_label()
        self.assertEqual(result.to_dict(), {
            "A": {"A": 0, "B": 5},
            "B": {"A": 1, "B": 0},
        })

    def test_unlabelled_sites_are_skipped_with_warning(self):
        """Test that transitions to unlabelled sites are excluded with a warning."""
        # unlabelled site3 has transitions
        self.site3.transitions = Counter({0: 10})
        # site0 (A) transitions to unlabelled site3
        self.site0.transitions = Counter({3: 7})
        with self.assertWarns(UserWarning):
            result = self.trajectory.transition_counts_by_label()
        # site3 should not appear; site0's transition to site3 is excluded
        self.assertNotIn(None, result.keys)
        self.assertEqual(result.to_dict(), {
            "A": {"A": 0, "B": 0},
            "B": {"A": 0, "B": 0},
        })

    def test_all_sites_unlabelled(self):
        """Test that all-unlabelled sites produce an empty table."""
        Site._newid = 0
        site = SphericalSite(frac_coords=np.array([0.0, 0.0, 0.0]), rcut=0.3)
        trajectory = Trajectory(sites=[site], atoms=[Atom(index=0)])
        result = trajectory.transition_counts_by_label()
        self.assertEqual(result.keys, ())
        self.assertEqual(result.matrix.shape, (0, 0))

    def test_square_output(self):
        """Test that labels appearing only as destinations still appear as keys."""
        # Only site0 (A) has transitions, to site2 (B)
        self.site0.transitions = Counter({2: 1})
        result = self.trajectory.transition_counts_by_label()
        # "B" should appear as a key even though it has no outgoing transitions
        self.assertIn("B", result.keys)
        np.testing.assert_array_equal(result.matrix[1], [0, 0])

    def test_intra_label_transitions(self):
        """Test transitions between sites that share the same label."""
        # site0 (A) -> site1 (A): this is an A->A transition
        self.site0.transitions = Counter({1: 4})
        result = self.trajectory.transition_counts_by_label()
        self.assertEqual(result.get("A", "A"), 4)

    def test_unlabelled_site_with_invalid_destination_raises(self):
        """Test that an unlabelled site transitioning to an invalid index raises."""
        self.site3.transitions = Counter({99: 5})
        with self.assertRaises(ValueError):
            self.trajectory.transition_counts_by_label()


class TransitionProbabilitiesTestCase(unittest.TestCase):
    """Tests for Trajectory.transition_probabilities_by_site() and transition_probabilities_by_label()."""

    def setUp(self):
        Site._newid = 0
        sites = [
            SphericalSite(frac_coords=np.array([0.0, 0.0, 0.0]), rcut=0.3, label="A"),
            SphericalSite(frac_coords=np.array([0.5, 0.5, 0.5]), rcut=0.3, label="B"),
            SphericalSite(frac_coords=np.array([0.5, 0.0, 0.5]), rcut=0.3, label="C"),
        ]
        self.atoms = [Atom(index=0)]
        self.trajectory = Trajectory(sites=sites, atoms=self.atoms)
        self.site0, self.site1, self.site2 = self.trajectory.sites
        self.sites = self.trajectory.sites

    def test_basic_normalisation(self):
        """Test row-normalised probabilities sum to 1.0."""
        self.site0.transitions = Counter({1: 3, 2: 1})  # total 4
        self.site1.transitions = Counter({0: 2, 2: 2})  # total 4
        result = self.trajectory.transition_probabilities_by_site()
        self.assertAlmostEqual(result.get(0, 1), 0.75)
        self.assertAlmostEqual(result.get(0, 2), 0.25)
        self.assertAlmostEqual(result.get(0, 0), 0.0)
        self.assertAlmostEqual(result.get(1, 0), 0.5)
        self.assertAlmostEqual(result.get(1, 2), 0.5)

    def test_by_label(self):
        """Test label-level probabilities are correctly normalised."""
        self.site0.transitions = Counter({1: 6, 2: 4})  # A: total 10
        self.site1.transitions = Counter({0: 3})         # B: total 3
        result = self.trajectory.transition_probabilities_by_label()
        self.assertAlmostEqual(result.get("A", "B"), 0.6)
        self.assertAlmostEqual(result.get("A", "C"), 0.4)
        self.assertAlmostEqual(result.get("B", "A"), 1.0)


class TransitionCustomKeysTestCase(unittest.TestCase):
    """Tests for custom key ordering on transition methods."""

    def setUp(self):
        Site._newid = 0
        sites = [
            SphericalSite(frac_coords=np.array([0.0, 0.0, 0.0]), rcut=0.3, label="A"),
            SphericalSite(frac_coords=np.array([0.5, 0.5, 0.5]), rcut=0.3, label="B"),
            SphericalSite(frac_coords=np.array([0.5, 0.0, 0.5]), rcut=0.3, label="C"),
        ]
        self.atoms = [Atom(index=0)]
        self.trajectory = Trajectory(sites=sites, atoms=self.atoms)
        self.site0, self.site1, self.site2 = self.trajectory.sites
        self.sites = self.trajectory.sites

    def test_custom_key_order_by_site(self):
        """Test that custom keys reorder rows and columns for counts."""
        self.site0.transitions = Counter({1: 3, 2: 1})
        self.site1.transitions = Counter({0: 2})
        result = self.trajectory.transition_counts_by_site(keys=[2, 0, 1])
        self.assertEqual(result.keys, (2, 0, 1))
        np.testing.assert_array_equal(result.matrix, np.array([
            [0, 0, 0],
            [1, 0, 3],
            [0, 2, 0],
        ]))

    def test_custom_key_order_by_label(self):
        """Test that custom keys reorder rows and columns for probabilities."""
        self.site0.transitions = Counter({1: 3, 2: 1})
        self.site1.transitions = Counter({0: 2})
        result = self.trajectory.transition_probabilities_by_label(keys=["C", "B", "A"])
        self.assertEqual(result.keys, ("C", "B", "A"))
        np.testing.assert_array_almost_equal(result.matrix, np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.25, 0.75, 0.0],
        ]))

    def test_custom_key_order_probabilities_by_site(self):
        """Test that custom keys reorder probabilities by site."""
        self.site0.transitions = Counter({1: 3, 2: 1})
        self.site1.transitions = Counter({0: 2})
        result = self.trajectory.transition_probabilities_by_site(keys=[2, 0, 1])
        self.assertEqual(result.keys, (2, 0, 1))
        np.testing.assert_array_almost_equal(result.matrix, np.array([
            [0.0, 0.0, 0.0],
            [0.25, 0.0, 0.75],
            [0.0, 1.0, 0.0],
        ]))

    def test_unknown_key_raises_value_error(self):
        """Test that an unknown key raises ValueError."""
        with self.assertRaises(ValueError):
            self.trajectory.transition_counts_by_label(keys=["A", "Z"])

    def test_subset_keys_raises_value_error(self):
        """Test that passing a subset of keys raises ValueError."""
        with self.assertRaises(ValueError):
            self.trajectory.transition_counts_by_label(keys=["A", "B"])

    def test_default_keys_are_sorted(self):
        """Test that keys are sorted by default."""
        self.site0.transitions = Counter({1: 3})
        result = self.trajectory.transition_counts_by_site()
        self.assertEqual(result.keys, (0, 1, 2))

    def test_default_label_keys_are_sorted(self):
        """Test that label keys are sorted by default."""
        self.site0.transitions = Counter({1: 3})
        result = self.trajectory.transition_counts_by_label()
        self.assertEqual(result.keys, ("A", "B", "C"))


class TrajectoryCommitmentRadiusTestCase(unittest.TestCase):
    """Tests for the commitment_radius argument to Trajectory."""

    def setUp(self):
        Site._newid = 0
        self.sites = [
            SphericalSite(frac_coords=np.array([0.3, 0.5, 0.5]), rcut=1.9, label="a"),
            SphericalSite(frac_coords=np.array([0.7, 0.5, 0.5]), rcut=1.9, label="b"),
        ]
        self.atoms = [Atom(index=0)]

    def test_commitment_off_by_default(self):
        """commitment_radius is None unless given."""
        trajectory = Trajectory(sites=self.sites, atoms=self.atoms)
        self.assertIsNone(trajectory.commitment_radius)

    def test_commitment_radius_is_stored(self):
        """The commitment_radius argument is stored on the trajectory."""
        trajectory = Trajectory(sites=self.sites, atoms=self.atoms,
                                commitment_radius={"a": 0.5, "b": 2.0})
        self.assertEqual(trajectory.commitment_radius, {"a": 0.5, "b": 2.0})

    def test_commitment_radius_is_read_only(self):
        """commitment_radius cannot be reassigned after construction."""
        trajectory = Trajectory(sites=self.sites, atoms=self.atoms,
                                commitment_radius=0.5)
        with self.assertRaises(AttributeError):
            trajectory.commitment_radius = 1.0

    def test_commitment_radius_copies_dict(self):
        """Changing the dict passed in does not change the stored radii."""
        radii = {"a": 0.5, "b": 2.0}
        trajectory = Trajectory(sites=self.sites, atoms=self.atoms,
                                commitment_radius=radii)
        radii["a"] = 9.0
        self.assertEqual(trajectory.commitment_radius, {"a": 0.5, "b": 2.0})

    def test_unknown_labels_are_ignored(self):
        """Radii for labels that no site has are accepted and kept."""
        trajectory = Trajectory(sites=self.sites, atoms=self.atoms,
                                commitment_radius={"a": 0.5, "b": 2.0, "c": 1.0})
        self.assertEqual(trajectory.commitment_radius, {"a": 0.5, "b": 2.0, "c": 1.0})

    def test_changing_returned_radii_has_no_effect(self):
        """Changing the dict returned by commitment_radius does not change it."""
        trajectory = Trajectory(sites=self.sites, atoms=self.atoms,
                                commitment_radius={"a": 0.5, "b": 2.0})
        trajectory.commitment_radius["a"] = 9.0
        self.assertEqual(trajectory.commitment_radius, {"a": 0.5, "b": 2.0})

    def test_non_positive_radius_raises(self):
        """Every commitment radius must be positive."""
        for radius in (0.0, -1.0, float("nan"), {"a": 0.5, "b": 0.0}):
            with self.subTest(radius=radius):
                with self.assertRaises(ValueError):
                    Trajectory(sites=self.sites, atoms=self.atoms,
                               commitment_radius=radius)

    def test_non_numeric_radius_raises(self):
        """A commitment radius must be a number or a dict of numbers."""
        for radius in ([1.0, 2.0], "1.0", np.array([1.0]), True,
                       {"a": "0.5", "b": 1.0}):
            with self.subTest(radius=radius):
                with self.assertRaisesRegex(TypeError, "commitment_radius"):
                    Trajectory(sites=self.sites, atoms=self.atoms,
                               commitment_radius=radius)

    def test_infinite_radius_is_allowed(self):
        """An infinite commitment radius is accepted."""
        trajectory = Trajectory(sites=self.sites, atoms=self.atoms,
                                commitment_radius=float("inf"))
        self.assertEqual(trajectory.commitment_radius, float("inf"))

    def test_missing_label_raises(self):
        """A dict of radii must cover every site label."""
        with self.assertRaises(ValueError):
            Trajectory(sites=self.sites, atoms=self.atoms,
                       commitment_radius={"a": 0.5})

    def test_dict_with_unlabelled_site_raises(self):
        """A dict of radii needs every site to have a label."""
        sites = [
            SphericalSite(frac_coords=np.array([0.3, 0.5, 0.5]), rcut=1.9, label="a"),
            SphericalSite(frac_coords=np.array([0.7, 0.5, 0.5]), rcut=1.9),
        ]
        with self.assertRaisesRegex(ValueError, "every site has a label"):
            Trajectory(sites=sites, atoms=self.atoms,
                       commitment_radius={"a": 0.5})


class TrajectoryTransitionCountingTestCase(unittest.TestCase):
    """Tests for transition counting during trajectory analysis."""

    def setUp(self):
        Site._newid = 0
        site_a = SphericalSite(frac_coords=np.array([0.25, 0.25, 0.25]), rcut=0.5)
        site_b = SphericalSite(frac_coords=np.array([0.75, 0.25, 0.25]), rcut=0.5)
        atom = Atom(index=0)
        self.trajectory = Trajectory(sites=[site_a, site_b], atoms=[atom])
        self.site_a, self.site_b = self.trajectory.sites
        self.atom = self.trajectory.atoms[0]
        lattice = Lattice.cubic(10.0)
        self.in_a = Structure(lattice, ["Li"], [[0.25, 0.25, 0.25]])
        self.between = Structure(lattice, ["Li"], [[0.5, 0.25, 0.25]])
        self.in_b = Structure(lattice, ["Li"], [[0.75, 0.25, 0.25]])

    def test_transition_recorded_between_appended_timesteps(self):
        """An atom moving A -> B records one A -> B transition (A has index 0)."""
        self.trajectory.trajectory_from_structures([self.in_a, self.in_b])
        self.assertEqual(self.site_a.index, 0)
        self.assertEqual(self.site_a.transitions, {self.site_b.index: 1})

    def test_transition_recorded_across_unassigned_timestep(self):
        """An atom moving A -> (between sites) -> B records one A -> B transition."""
        self.trajectory.trajectory_from_structures([self.in_a, self.between, self.in_b])
        self.assertEqual(self.atom.trajectory,
                         [self.site_a.index, None, self.site_b.index])
        self.assertEqual(self.site_a.transitions, {self.site_b.index: 1})

    def test_no_transition_when_atom_returns_to_same_site(self):
        """A -> A -> (between sites) -> A records no transitions."""
        self.trajectory.trajectory_from_structures(
            [self.in_a, self.in_a, self.between, self.in_a])
        self.assertEqual(self.site_a.transitions, Counter())
        self.assertEqual(self.site_b.transitions, Counter())

    def test_analyse_structure_records_no_transitions(self):
        """Direct analyse_structure calls do not record transitions."""
        self.trajectory.append_timestep(self.in_a)
        self.trajectory.analyse_structure(self.in_b)
        self.trajectory.analyse_structure(self.in_b)
        self.assertEqual(self.site_a.transitions, Counter())
        self.assertEqual(self.site_b.transitions, Counter())

    def test_analyse_structure_does_not_affect_later_transitions(self):
        """A one-off analysis between appended timesteps is ignored for transitions."""
        self.trajectory.analyse_structure(self.in_b)
        self.trajectory.append_timestep(self.in_a)
        self.trajectory.analyse_structure(self.in_b)
        self.trajectory.append_timestep(self.in_a)
        self.assertEqual(self.site_a.transitions, Counter())
        self.assertEqual(self.site_b.transitions, Counter())


class TrajectoryCommitmentTestCase(unittest.TestCase):
    """Tests for spatial commitment during trajectory analysis."""

    def setUp(self):
        Site._newid = 0
        self.site_a = SphericalSite(frac_coords=np.array([0.3, 0.5, 0.5]), rcut=1.9, label="a")
        self.site_b = SphericalSite(frac_coords=np.array([0.7, 0.5, 0.5]), rcut=1.9, label="b")
        self.lattice = Lattice.cubic(10.0)
        # Fractional x positions (y = z = 0.5). *_core is at a site centre.
        # *_edge is inside a site, 1.5 Angstrom from its centre, so outside
        # the default 0.5 Angstrom core. gap is in neither site.
        self.x = {"a_core": 0.30, "a_edge": 0.45, "gap": 0.50,
                  "b_edge": 0.55, "b_core": 0.70}

    def make_trajectory(self, n_atoms=1, commitment_radius=0.5):
        return Trajectory(sites=[self.site_a, self.site_b],
                          atoms=[Atom(index=i) for i in range(n_atoms)],
                          commitment_radius=commitment_radius)

    def frame(self, *positions):
        coords = [[self.x[p], 0.5, 0.5] for p in positions]
        return Structure(self.lattice, ["Li"] * len(positions), coords)

    def test_excursion_outside_core_records_no_transition(self):
        """A -> B outside its core -> A stays in A and records no transition."""
        trajectory = self.make_trajectory()
        trajectory.trajectory_from_structures(
            [self.frame("a_core"), self.frame("b_edge"), self.frame("a_core")])
        self.assertEqual(trajectory.atoms[0].trajectory, [0, 0, 0])
        self.assertEqual(trajectory.sites[0].transitions, Counter())
        self.assertEqual(trajectory.sites[1].trajectory, [[], [], []])

    def test_transition_recorded_on_entering_new_core(self):
        """A -> B outside its core -> B core records one A -> B transition."""
        trajectory = self.make_trajectory()
        trajectory.trajectory_from_structures(
            [self.frame("a_core"), self.frame("b_edge"), self.frame("b_core")])
        self.assertEqual(trajectory.atoms[0].trajectory, [0, 0, 1])
        self.assertEqual(trajectory.sites[0].transitions, {1: 1})

    def test_atom_stays_committed_through_gap(self):
        """A -> gap -> B core gives [A, A, B] and one A -> B transition."""
        trajectory = self.make_trajectory()
        trajectory.trajectory_from_structures(
            [self.frame("a_core"), self.frame("gap"), self.frame("b_core")])
        self.assertEqual(trajectory.atoms[0].trajectory, [0, 0, 1])
        self.assertEqual(trajectory.sites[0].transitions, {1: 1})

    def test_first_assignment_commits_outside_core(self):
        """In its first assigned frame an atom commits to its site, core or not."""
        trajectory = self.make_trajectory()
        trajectory.trajectory_from_structures(
            [self.frame("b_edge"), self.frame("b_edge")])
        self.assertEqual(trajectory.atoms[0].trajectory, [1, 1])
        self.assertEqual(trajectory.sites[1].transitions, Counter())

    def test_points_follow_geometric_site(self):
        """Positions are recorded with the site the atom is in, not its committed site."""
        trajectory = self.make_trajectory()
        trajectory.trajectory_from_structures(
            [self.frame("a_core"), self.frame("b_edge")])
        self.assertEqual(len(trajectory.sites[0].points), 1)
        self.assertEqual(len(trajectory.sites[1].points), 1)
        self.assertEqual(trajectory.sites[1].trajectory, [[], []])

    def test_site_can_hold_two_atoms(self):
        """An atom in transit and a newly committed atom can share a site."""
        trajectory = self.make_trajectory(n_atoms=2)
        trajectory.trajectory_from_structures(
            [self.frame("a_core", "b_core"), self.frame("b_edge", "a_core")])
        self.assertEqual(trajectory.sites[0].trajectory[1], [0, 1])
        self.assertEqual(trajectory.sites[1].trajectory[1], [])

    def test_excursion_stays_in_one_residence_run(self):
        """An excursion that does not commit stays inside one residence run."""
        trajectory = self.make_trajectory()
        trajectory.trajectory_from_structures(
            [self.frame(p) for p in
             ("b_core", "a_core", "a_core", "b_edge", "a_core", "b_core")])
        self.assertEqual(trajectory.atoms[0].trajectory, [1, 0, 0, 0, 0, 1])
        self.assertEqual(trajectory.sites[0].residence_times(), (4,))

    def test_radius_per_label(self):
        """Each site uses the commitment radius for its label."""
        trajectory = self.make_trajectory(commitment_radius={"a": 0.5, "b": 2.0})
        trajectory.trajectory_from_structures(
            [self.frame("a_core"), self.frame("b_edge"), self.frame("a_edge")])
        self.assertEqual(trajectory.atoms[0].trajectory, [0, 1, 1])
        self.assertEqual(trajectory.sites[0].transitions, {1: 1})

    def test_recent_site_follows_geometric_site(self):
        """An atom in transit has its geometric site as its most recent site."""
        trajectory = self.make_trajectory()
        trajectory.trajectory_from_structures(
            [self.frame("a_core"), self.frame("b_edge")])
        atom = trajectory.atoms[0]
        self.assertEqual(atom.committed_site, 0)
        self.assertEqual(atom.most_recent_site, 1)

    def test_analyse_structure_is_geometric(self):
        """analyse_structure updates only the geometric state."""
        trajectory = self.make_trajectory()
        trajectory.append_timestep(self.frame("a_core"))
        trajectory.analyse_structure(self.frame("b_core"))
        self.assertEqual(trajectory.geometric_sites, [1])
        self.assertEqual(trajectory.committed_sites, [0])
        self.assertEqual(trajectory.site_occupations, [[], [0]])
        self.assertEqual(trajectory.sites[0].transitions, Counter())
        trajectory.analyse_structure(self.frame("gap"))
        self.assertEqual(trajectory.geometric_sites, [None])
        self.assertEqual(trajectory.committed_sites, [0])

    def test_atom_sites_is_deprecated_and_gives_the_committed_sites(self):
        """With commitment, atom_sites warns and gives the committed sites."""
        trajectory = self.make_trajectory()
        trajectory.trajectory_from_structures(
            [self.frame("a_core"), self.frame("b_edge")])
        with self.assertWarns(FutureWarning):
            atom_sites = trajectory.atom_sites
        self.assertEqual(atom_sites, trajectory.committed_sites)
        self.assertEqual(atom_sites, [0])

    def test_append_records_the_committed_site(self):
        """After an append, in_site is geometric; the trajectory and
        occupations are committed."""
        trajectory = self.make_trajectory()
        trajectory.trajectory_from_structures(
            [self.frame("a_core"), self.frame("b_edge")])
        atom = trajectory.atoms[0]
        self.assertEqual(atom.in_site, 1)
        self.assertEqual(atom.committed_site, 0)
        self.assertEqual(atom.trajectory, [0, 0])
        self.assertEqual(trajectory.sites[0].contains_atoms, [0])
        self.assertEqual(trajectory.sites[1].contains_atoms, [])

    def test_geometric_trajectory_holds_the_geometric_sites(self):
        """geometric_trajectory records the site the atom is inside at each
        timestep."""
        trajectory = self.make_trajectory()
        trajectory.trajectory_from_structures(
            [self.frame(p) for p in ("a_core", "b_edge", "gap", "b_core")])
        atom = trajectory.atoms[0]
        self.assertEqual(atom.geometric_trajectory, [0, 1, None, 1])
        self.assertEqual(atom.trajectory, [0, 0, 0, 1])
        self.assertEqual(trajectory.geometric_trajectory, [[0], [1], [None], [1]])

    def test_without_commitment_there_is_no_committed_site(self):
        """Without commitment, committed_sites is None and the trajectory is
        geometric."""
        trajectory = self.make_trajectory(commitment_radius=None)
        trajectory.trajectory_from_structures(
            [self.frame(p) for p in ("a_core", "b_edge", "gap", "b_core")])
        self.assertEqual(trajectory.atoms[0].geometric_trajectory, [])
        self.assertEqual(trajectory.geometric_trajectory, trajectory.atoms_trajectory)
        self.assertEqual(trajectory.committed_sites, [None])
        self.assertEqual(trajectory.geometric_sites, [1])

    def test_geometric_trajectory_matches_an_analysis_without_commitment(self):
        """Without overlapping sites, the geometric sites do not depend on
        commitment."""
        sites = [SphericalSite(frac_coords=np.array([x, 0.5, 0.5]), rcut=1.0)
                 for x in (0.125, 0.375, 0.625, 0.875)]
        rng = np.random.default_rng(8)
        frames = [Structure(self.lattice, ["Li"] * 3,
                            [[x, 0.5, 0.5] for x in rng.random(3)])
                  for _ in range(100)]
        without = Trajectory(sites=sites, atoms=[Atom(index=i) for i in range(3)])
        without.trajectory_from_structures(frames)
        expected = without.atoms_trajectory
        committed = Trajectory(sites=sites, atoms=[Atom(index=i) for i in range(3)],
                               commitment_radius=0.5)
        committed.trajectory_from_structures(frames)
        self.assertEqual(committed.geometric_trajectory, expected)
        self.assertNotEqual(committed.atoms_trajectory, expected)

    def test_reset_clears_geometric_trajectory(self):
        """Trajectory.reset() clears the geometric trajectories."""
        trajectory = self.make_trajectory()
        trajectory.trajectory_from_structures(
            [self.frame("a_core"), self.frame("b_edge")])
        trajectory.reset()
        self.assertEqual(trajectory.atoms[0].geometric_trajectory, [])
        self.assertEqual(trajectory.geometric_trajectory, [])

    def test_reset_clears_committed_site(self):
        """Trajectory.reset() clears each atom's committed site."""
        trajectory = self.make_trajectory()
        trajectory.append_timestep(self.frame("a_core"))
        trajectory.reset()
        self.assertIsNone(trajectory.atoms[0].committed_site)

    def test_new_trajectory_clears_committed_sites(self):
        """Atoms reused in a new Trajectory start with no committed site while leaving the first untouched."""
        atom = Atom(index=0)
        first = Trajectory(sites=[self.site_a, self.site_b], atoms=[atom],
                           commitment_radius=0.5)
        first.append_timestep(self.frame("a_core"))
        second = Trajectory(sites=first.sites, atoms=first.atoms,
                            commitment_radius=0.5)
        self.assertIsNone(second.atoms[0].committed_site)
        self.assertEqual(first.atoms[0].committed_site, self.site_a.index)

    def test_invalid_radius_leaves_committed_sites_unchanged(self):
        """A Trajectory that fails validation does not clear its atoms' committed sites."""
        atom = Atom(index=0)
        first = Trajectory(sites=[self.site_a, self.site_b], atoms=[atom],
                           commitment_radius=0.5)
        first.append_timestep(self.frame("a_core"))
        with self.assertRaises(ValueError):
            Trajectory(sites=first.sites, atoms=first.atoms,
                       commitment_radius=-1.0)
        self.assertEqual(first.atoms[0].committed_site, self.site_a.index)

    def test_atom_unassigned_at_first_commits_on_first_assignment(self):
        """An atom in no site at first commits to the first site it is assigned to."""
        trajectory = self.make_trajectory()
        trajectory.trajectory_from_structures(
            [self.frame("gap"), self.frame("b_edge"), self.frame("b_edge")])
        self.assertEqual(trajectory.atoms[0].trajectory, [None, 1, 1])
        self.assertEqual(trajectory.sites[1].transitions, Counter())

    def test_move_through_one_site_into_another_core(self):
        """Committed to A, through B outside its core, into C's core records A -> C."""
        lattice = Lattice.cubic(20.0)
        sites = [SphericalSite(frac_coords=np.array([x, 0.5, 0.5]), rcut=1.9)
                 for x in (0.2, 0.4, 0.6)]
        site_a, site_b, site_c = sites
        trajectory = Trajectory(sites=sites, atoms=[Atom(index=0)],
                                commitment_radius=0.5)
        trajectory.trajectory_from_structures(
            [Structure(lattice, ["Li"], [[x, 0.5, 0.5]]) for x in (0.2, 0.475, 0.6)])
        self.assertEqual(trajectory.atoms[0].trajectory,
                         [site_a.index, site_a.index, site_c.index])
        self.assertEqual(trajectory.sites[0].transitions, {site_c.index: 1})
        self.assertEqual(trajectory.sites[1].transitions, Counter())

    def test_core_reached_across_periodic_boundary(self):
        """The core check uses the minimum-image distance across the cell boundary."""
        site_a = SphericalSite(frac_coords=np.array([0.97, 0.5, 0.5]), rcut=1.9)
        site_b = SphericalSite(frac_coords=np.array([0.40, 0.5, 0.5]), rcut=1.9)
        trajectory = Trajectory(sites=[site_a, site_b], atoms=[Atom(index=0)],
                                commitment_radius=0.6)
        trajectory.trajectory_from_structures([
            Structure(self.lattice, ["Li"], [[0.40, 0.5, 0.5]]),
            Structure(self.lattice, ["Li"], [[0.02, 0.5, 0.5]]),
        ])
        self.assertEqual(trajectory.atoms[0].trajectory, [site_b.index, site_a.index])

    def test_without_commitment_atom_follows_geometric_site(self):
        """Without commitment, A -> B outside its core -> A records two transitions."""
        trajectory = self.make_trajectory(commitment_radius=None)
        trajectory.trajectory_from_structures(
            [self.frame("a_core"), self.frame("b_edge"), self.frame("a_core")])
        self.assertEqual(trajectory.atoms[0].trajectory, [0, 1, 0])
        self.assertEqual(trajectory.sites[0].transitions, {1: 1})
        self.assertEqual(trajectory.sites[1].transitions, {0: 1})


    def commitment_candidate(self, trajectory, frac_coords):
        """An atom inside site b, committed to site a, at the given coordinates."""
        atom = trajectory.atoms[0]
        atom._frac_coords = np.array(frac_coords)
        atom.in_site = 1
        atom.committed_site = 0
        return atom

    def test_commitment_raises_for_non_finite_coordinates(self):
        """The commitment distance of an atom with a NaN coordinate raises ValueError."""
        trajectory = self.make_trajectory()
        self.commitment_candidate(trajectory, [np.nan, 0.5, 0.5])
        with self.assertRaisesRegex(ValueError, "must be finite"):
            trajectory._apply_commitment({0: 100.0, 1: 100.0}, self.lattice.matrix)

    def test_commitment_raises_for_singular_lattice(self):
        """The commitment distance in a singular lattice raises ValueError."""
        trajectory = self.make_trajectory()
        self.commitment_candidate(trajectory, [self.x["b_core"], 0.5, 0.5])
        singular = np.array([[10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 0.0, 10.0]])
        with self.assertRaisesRegex(ValueError, "lattice_matrix must not be singular"):
            trajectory._apply_commitment({0: 100.0, 1: 100.0}, singular)


class PolyhedralCommitmentTestCase(unittest.TestCase):
    """Tests for commitment with polyhedral sites."""

    def setUp(self):
        Site._newid = 0
        # Two tetrahedra sharing the face (v0, v1, v2) in the plane x = 5 Angstrom.
        # Tetrahedron A has apex v3 and tetrahedron B has apex v4; their
        # centres are at x = 4.6 and x = 5.4 Angstrom.
        self.vertices = [(5.0, 5.0, 6.0), (5.0, 4.134, 4.5), (5.0, 5.866, 4.5),
                         (3.4, 5.0, 5.0), (6.6, 5.0, 5.0)]
        self.lattice = Lattice.cubic(10.0)
        self.tet_a = PolyhedralSite(vertex_indices=[0, 1, 2, 3], reference_center=[0.46, 0.5, 0.5])
        self.tet_b = PolyhedralSite(vertex_indices=[0, 1, 2, 4], reference_center=[0.54, 0.5, 0.5])
        self.trajectory = Trajectory(sites=[self.tet_a, self.tet_b],
                                     atoms=[Atom(index=5)],
                                     commitment_radius=0.2)

    def frame(self, li, shift=(0.0, 0.0, 0.0)):
        coords = [np.add(v, shift) for v in self.vertices] + [np.add(li, shift)]
        return Structure(self.lattice, ["S"] * 5 + ["Li"], coords,
                         coords_are_cartesian=True)

    def test_commitment_uses_current_polyhedron_centre(self):
        """The atom commits to B at B's centre after the whole framework has moved."""
        self.trajectory.trajectory_from_structures([
            self.frame((4.6, 5.0, 5.0)),
            self.frame((5.1, 5.0, 5.0)),
            self.frame((5.4, 5.0, 5.0), shift=(0.0, 1.0, 0.0)),
        ])
        self.assertEqual(self.trajectory.atoms[0].trajectory, [0, 0, 1])
        self.assertEqual(self.trajectory.sites[0].transitions, {1: 1})


class DynamicVoronoiCommitmentTestCase(unittest.TestCase):
    """Tests for commitment with dynamic Voronoi sites."""

    def setUp(self):
        Site._newid = 0
        # Site A is defined by four reference atoms around (3, 5, 5) Angstrom
        # and site B by four around (7, 5, 5). Their centres are the means of
        # the current reference positions.
        offsets = [(0.0, -1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (0.0, 0.0, 1.0)]
        self.reference = ([np.add((3.0, 5.0, 5.0), d) for d in offsets]
                          + [np.add((7.0, 5.0, 5.0), d) for d in offsets])
        self.lattice = Lattice.cubic(10.0)
        self.site_a = DynamicVoronoiSite(reference_indices=[0, 1, 2, 3], reference_center=[0.3, 0.5, 0.5])
        self.site_b = DynamicVoronoiSite(reference_indices=[4, 5, 6, 7], reference_center=[0.7, 0.5, 0.5])
        self.trajectory = Trajectory(sites=[self.site_a, self.site_b],
                                     atoms=[Atom(index=8)],
                                     commitment_radius=0.2)

    def frame(self, li, shift=(0.0, 0.0, 0.0)):
        coords = [np.add(r, shift) for r in self.reference] + [np.add(li, shift)]
        return Structure(self.lattice, ["S"] * 8 + ["Li"], coords,
                         coords_are_cartesian=True)

    def test_commitment_uses_current_dynamic_centre(self):
        """The atom commits to B at B's centre after the reference atoms have moved."""
        self.trajectory.trajectory_from_structures([
            self.frame((3.0, 5.0, 5.0)),
            self.frame((7.3, 5.0, 5.0)),
            self.frame((7.0, 5.0, 5.0), shift=(0.0, 1.0, 0.0)),
        ])
        self.assertEqual(self.trajectory.atoms[0].trajectory, [0, 0, 1])
        self.assertEqual(self.trajectory.sites[0].transitions, {1: 1})


class TransitionEventsDerivationTestCase(unittest.TestCase):
    """Transition events derived from hand-built atom trajectories."""

    def setUp(self):
        Site._newid = 0
        self.sites = [SphericalSite(frac_coords=np.array([x, 0.5, 0.5]), rcut=1.0)
                      for x in (0.1, 0.4, 0.7)]

    def make_trajectory(self, atom_trajectories, atom_indices=None, timesteps=None):
        """A trajectory whose atoms have the given stored trajectories."""
        if atom_indices is None:
            atom_indices = list(range(len(atom_trajectories)))
        atoms = [Atom(index=i) for i in atom_indices]
        trajectory = Trajectory(sites=self.sites, atoms=atoms)
        for atom, sites in zip(trajectory.atoms, atom_trajectories):
            atom.trajectory = list(sites)
        n_frames = len(atom_trajectories[0])
        trajectory.timesteps = (list(range(1, n_frames + 1))
                                if timesteps is None else list(timesteps))
        return trajectory

    def assert_events(self, events, expected):
        """The events, as (frame, atom, from_site, to_site) tuples, in order."""
        self.assertIsInstance(events, TransitionEvents)
        self.assertEqual([(e.frame, e.atom, e.from_site, e.to_site) for e in events],
                         expected)

    def test_single_transition(self):
        trajectory = self.make_trajectory([[0, 0, 1, 1]])
        self.assert_events(trajectory.transition_events(), [(2, 0, 0, 1)])

    def test_events_are_sorted_by_frame_then_atom_index(self):
        """Atoms given out of index order are sorted by atom index within a frame."""
        trajectory = self.make_trajectory(
            [[0, 1, 1, 2], [1, 2, 2, 0]], atom_indices=[8, 4])
        self.assert_events(trajectory.transition_events(),
                           [(1, 4, 1, 2), (1, 8, 0, 1), (3, 4, 2, 0), (3, 8, 1, 2)])

    def test_unassigned_gap_between_two_sites_gives_one_event_on_arrival(self):
        trajectory = self.make_trajectory([[0, None, None, 2, 2]])
        self.assert_events(trajectory.transition_events(), [(3, 0, 0, 2)])

    def test_gap_returning_to_the_same_site_gives_no_event(self):
        trajectory = self.make_trajectory([[1, None, 1, 1]])
        self.assert_events(trajectory.transition_events(), [])

    def test_first_assignment_is_not_a_transition(self):
        trajectory = self.make_trajectory([[None, None, 1, 2]])
        self.assert_events(trajectory.transition_events(), [(3, 0, 1, 2)])

    def test_atom_never_assigned_gives_no_events(self):
        trajectory = self.make_trajectory([[None, None, None], [0, 1, 1]])
        self.assert_events(trajectory.transition_events(), [(1, 1, 0, 1)])

    def test_several_transitions_of_one_atom(self):
        trajectory = self.make_trajectory([[0, 1, None, 2, 0]])
        self.assert_events(trajectory.transition_events(),
                           [(1, 0, 0, 1), (3, 0, 1, 2), (4, 0, 2, 0)])

    def test_timesteps_are_the_labels_of_each_event_frame(self):
        trajectory = self.make_trajectory([[0, 0, 1, 2]], timesteps=[10, 20, 30, 40])
        np.testing.assert_array_equal(trajectory.transition_events().timestep, [30, 40])

    def test_no_frames_gives_no_events(self):
        trajectory = Trajectory(sites=self.sites, atoms=[Atom(index=0)])
        events = trajectory.transition_events()
        self.assertEqual(len(events), 0)
        self.assertEqual(len(events.timestep), 0)


class TransitionEventsFromAnalysisTestCase(unittest.TestCase):
    """Transition events from analysed structures match the live transition counts."""

    def setUp(self):
        Site._newid = 0
        self.lattice = Lattice.cubic(10.0)
        # Four sites 2.5 A apart along x, radius 1.0 A: atoms between them are unassigned.
        self.sites = [SphericalSite(frac_coords=np.array([x, 0.5, 0.5]), rcut=1.0)
                      for x in (0.125, 0.375, 0.625, 0.875)]

    def random_frames(self, n_frames, n_atoms, seed):
        """Atoms at random positions along the line of sites."""
        rng = np.random.default_rng(seed)
        return [Structure(self.lattice, ["Li"] * n_atoms,
                          [[x, 0.5, 0.5] for x in rng.random(n_atoms)])
                for _ in range(n_frames)]

    def assert_events_match_transition_counts(self, trajectory):
        events = trajectory.transition_events()
        from_events = Counter(zip(events.from_site.tolist(), events.to_site.tolist()))
        live = Counter({(site.index, to_site): count
                        for site in trajectory.sites
                        for to_site, count in site.transitions.items()})
        self.assertGreater(len(events), 0)
        self.assertEqual(from_events, live)

    def test_events_match_transition_counts_without_commitment(self):
        trajectory = Trajectory(sites=self.sites, atoms=[Atom(index=i) for i in range(3)])
        trajectory.trajectory_from_structures(self.random_frames(200, 3, seed=1))
        self.assert_events_match_transition_counts(trajectory)

    def test_events_match_transition_counts_with_commitment(self):
        trajectory = Trajectory(sites=self.sites, atoms=[Atom(index=i) for i in range(3)],
                                commitment_radius=0.5)
        trajectory.trajectory_from_structures(self.random_frames(200, 3, seed=2))
        self.assert_events_match_transition_counts(trajectory)

    def test_each_event_matches_the_stored_trajectory(self):
        """The atom is in from_site before the event's frame and in to_site at it."""
        trajectory = Trajectory(sites=self.sites, atoms=[Atom(index=i) for i in range(3)])
        trajectory.trajectory_from_structures(self.random_frames(100, 3, seed=3))
        events = trajectory.transition_events()
        frames = trajectory.atoms_trajectory
        self.assertGreater(len(events), 0)
        for event in events:
            column = trajectory.atom_lookup[event.atom]
            self.assertEqual(frames[event.frame][column], event.to_site)
            earlier = [frames[f][column] for f in range(event.frame)]
            self.assertEqual([s for s in earlier if s is not None][-1], event.from_site)

    def test_timesteps_follow_trajectory_from_structures(self):
        trajectory = Trajectory(sites=self.sites, atoms=[Atom(index=0)])
        trajectory.trajectory_from_structures(self.random_frames(50, 1, seed=4))
        events = trajectory.transition_events()
        np.testing.assert_array_equal(events.timestep, events.frame + 1)

    def test_timestep_is_none_when_some_frames_have_no_label(self):
        trajectory = Trajectory(sites=self.sites, atoms=[Atom(index=0)])
        frames = self.random_frames(40, 1, seed=5)
        for t, structure in enumerate(frames):
            trajectory.append_timestep(structure, t=t if t % 2 == 0 else None)
        self.assertIsNone(trajectory.transition_events().timestep)

    def test_later_frames_appear_in_a_later_call(self):
        trajectory = Trajectory(sites=self.sites, atoms=[Atom(index=i) for i in range(3)])
        frames = self.random_frames(100, 3, seed=6)
        trajectory.trajectory_from_structures(frames[:50])
        first = trajectory.transition_events()
        for t, structure in enumerate(frames[50:], start=51):
            trajectory.append_timestep(structure, t=t)
        second = trajectory.transition_events()
        self.assertGreater(len(second), len(first))
        np.testing.assert_array_equal(second.frame[:len(first)], first.frame)
        self.assert_events_match_transition_counts(trajectory)

    def test_reset_gives_no_events(self):
        trajectory = Trajectory(sites=self.sites, atoms=[Atom(index=0)])
        trajectory.trajectory_from_structures(self.random_frames(50, 1, seed=7))
        trajectory.reset()
        self.assertEqual(len(trajectory.transition_events()), 0)


class EntryFramesFromHandBuiltTrajectoriesTestCase(unittest.TestCase):
    """Entry frames derived from hand-built committed and geometric trajectories."""

    def setUp(self):
        Site._newid = 0
        self.sites = [SphericalSite(frac_coords=np.array([x, 0.5, 0.5]), rcut=1.0)
                      for x in (0.1, 0.4, 0.7)]

    def make_trajectory(self, committed, geometric, atom_indices=None, timesteps=None):
        """A trajectory with commitment whose atoms have the given stored trajectories."""
        if atom_indices is None:
            atom_indices = list(range(len(committed)))
        atoms = [Atom(index=i) for i in atom_indices]
        trajectory = Trajectory(sites=self.sites, atoms=atoms, commitment_radius=0.5)
        for atom, counted, inside in zip(trajectory.atoms, committed, geometric):
            atom.trajectory = list(counted)
            atom.geometric_trajectory = list(inside)
        n_frames = len(committed[0])
        trajectory.timesteps = (list(range(1, n_frames + 1))
                                if timesteps is None else list(timesteps))
        return trajectory

    def entry_frames(self, events):
        """(frame, atom, entry_frame) for each event, in order."""
        return [(e.frame, e.atom, e.entry_frame) for e in events]

    def test_entry_frames_line_up_with_atoms_given_out_of_index_order(self):
        trajectory = self.make_trajectory(
            committed=[[0, 0, 0, 1], [1, 1, 1, 2]],
            geometric=[[0, 1, 1, 1], [1, 1, 2, 2]],
            atom_indices=[8, 4])
        self.assertEqual(self.entry_frames(trajectory.transition_events()),
                         [(3, 4, 2), (3, 8, 1)])

    def test_entry_timestep_is_the_label_of_the_entry_frame(self):
        trajectory = self.make_trajectory(
            committed=[[0, 0, 0, 1]], geometric=[[0, 1, 1, 1]],
            timesteps=[10, 20, 30, 40])
        events = trajectory.transition_events()
        np.testing.assert_array_equal(events.timestep, [40])
        np.testing.assert_array_equal(events.entry_timestep, [20])

    def test_entry_timestep_is_none_unless_every_frame_has_a_label(self):
        trajectory = self.make_trajectory(
            committed=[[0, 0, 0, 1]], geometric=[[0, 1, 1, 1]], timesteps=[10, 20])
        events = trajectory.transition_events()
        self.assertIsNone(events.timestep)
        self.assertIsNone(events.entry_timestep)
        self.assertIsNone(events[0].entry_timestep)

    def test_no_frames_with_commitment_gives_no_events(self):
        trajectory = Trajectory(sites=self.sites, atoms=[Atom(index=0)],
                                commitment_radius=0.5)
        events = trajectory.transition_events()
        self.assertEqual(len(events), 0)
        self.assertEqual(len(events.entry_frame), 0)
        self.assertEqual(len(events.entry_timestep), 0)


class EntryFramesFromAnalysisTestCase(unittest.TestCase):
    """Entry frames from analysed structures, with and without commitment."""

    def setUp(self):
        Site._newid = 0
        self.lattice = Lattice.cubic(10.0)
        self.site_a = SphericalSite(frac_coords=np.array([0.3, 0.5, 0.5]), rcut=1.9)
        self.site_b = SphericalSite(frac_coords=np.array([0.7, 0.5, 0.5]), rcut=1.9)
        # As in TrajectoryCommitmentTestCase: *_core at a site centre, *_edge
        # inside a site but outside a 0.5 A core, gap in neither site.
        self.x = {"a_core": 0.30, "a_edge": 0.45, "gap": 0.50,
                  "b_edge": 0.55, "b_core": 0.70}

    def events_for(self, *positions):
        """Transition events of one atom passing through the given positions, with commitment."""
        trajectory = Trajectory(sites=[self.site_a, self.site_b], atoms=[Atom(index=0)],
                                commitment_radius=0.5)
        trajectory.trajectory_from_structures(
            [Structure(self.lattice, ["Li"], [[self.x[p], 0.5, 0.5]]) for p in positions])
        return trajectory.transition_events()

    def test_entry_frame_is_where_the_atom_crossed_into_the_site(self):
        events = self.events_for("a_core", "a_core", "b_edge", "b_edge", "b_core")
        self.assertEqual([(e.frame, e.entry_frame) for e in events], [(4, 2)])

    def test_an_earlier_visit_that_did_not_last_is_not_the_entry(self):
        events = self.events_for("a_core", "b_edge", "a_core", "b_edge", "b_edge", "b_core")
        self.assertEqual([(e.frame, e.entry_frame) for e in events], [(5, 3)])

    def test_a_gap_breaks_the_run(self):
        events = self.events_for("a_core", "b_edge", "gap", "b_edge", "b_core")
        self.assertEqual([(e.frame, e.entry_frame) for e in events], [(4, 3)])

    def test_entering_at_the_core_commits_in_the_entry_frame(self):
        events = self.events_for("a_core", "a_core", "b_core")
        self.assertEqual([(e.frame, e.entry_frame) for e in events], [(2, 2)])

    def random_trajectory(self, commitment_radius, seed):
        """Three atoms at random positions along four sites, 100 frames."""
        sites = [SphericalSite(frac_coords=np.array([x, 0.5, 0.5]), rcut=1.0)
                 for x in (0.125, 0.375, 0.625, 0.875)]
        rng = np.random.default_rng(seed)
        frames = [Structure(self.lattice, ["Li"] * 3,
                            [[x, 0.5, 0.5] for x in rng.random(3)])
                  for _ in range(100)]
        trajectory = Trajectory(sites=sites, atoms=[Atom(index=i) for i in range(3)],
                                commitment_radius=commitment_radius)
        trajectory.trajectory_from_structures(frames)
        return trajectory

    def test_without_commitment_entry_equals_frame(self):
        events = self.random_trajectory(commitment_radius=None, seed=9).transition_events()
        self.assertGreater(len(events), 0)
        np.testing.assert_array_equal(events.entry_frame, events.frame)
        np.testing.assert_array_equal(events.entry_timestep, events.timestep)

    def test_with_commitment_the_atom_stays_in_the_site_from_entry_to_frame(self):
        trajectory = self.random_trajectory(commitment_radius=0.5, seed=10)
        events = trajectory.transition_events()
        inside = trajectory.geometric_trajectory
        self.assertGreater(len(events), 0)
        self.assertTrue((events.entry_frame < events.frame).any())
        previous_frame = {}
        for event in events:
            column = trajectory.atom_lookup[event.atom]
            for f in range(event.entry_frame, event.frame + 1):
                self.assertEqual(inside[f][column], event.to_site)
            if event.entry_frame > 0:
                self.assertNotEqual(inside[event.entry_frame - 1][column], event.to_site)
            self.assertGreater(event.entry_frame, previous_frame.get(event.atom, -1))
            previous_frame[event.atom] = event.frame


class TrajectoryCopyIsolationTestCase(unittest.TestCase):
    """Tests that Trajectory copies its atoms and sites and isolates state."""

    def setUp(self):
        Site.reset_index()
        self.lattice = Lattice.cubic(10.0)

    def test_two_trajectories_from_same_sites_and_atoms_are_independent(self):
        """Building and running a second trajectory does not clear or mix with the first."""
        sites = [
            SphericalSite(frac_coords=np.array([0.3, 0.5, 0.5]), rcut=1.9, label="a"),
            SphericalSite(frac_coords=np.array([0.7, 0.5, 0.5]), rcut=1.9, label="b"),
        ]
        atoms = [Atom(index=0, species_string="Li")]
        frames = [
            Structure(self.lattice, ["Li"], [[0.30, 0.5, 0.5]]),
            Structure(self.lattice, ["Li"], [[0.55, 0.5, 0.5]]),
            Structure(self.lattice, ["Li"], [[0.30, 0.5, 0.5]]),
        ]

        # Pre-populate caller objects with prior analysis state to ensure they stay untouched
        sites[0].trajectory = [[99]]
        sites[0].contains_atoms = [99]
        sites[0].transitions[1] = 7
        atoms[0].trajectory = [99]
        atoms[0].in_site = 99
        atoms[0].committed_site = 99
        atoms[0].update_recent_site(99)

        t_plain = Trajectory(sites=sites, atoms=atoms)
        t_plain.trajectory_from_structures(frames)

        # Building a second trajectory from the same sites/atoms (or from t_plain's objects)
        # must NOT clear t_plain or caller's objects.
        t_commit = Trajectory(sites=sites, atoms=atoms, commitment_radius=0.5)
        t_from_plain = Trajectory(sites=t_plain.sites, atoms=t_plain.atoms, commitment_radius=0.5)
        t_commit.trajectory_from_structures(frames)
        t_from_plain.trajectory_from_structures(frames[:2])

        # t_plain still has its full uncommitted results
        self.assertEqual(t_plain.atoms_trajectory, [[0], [1], [0]])
        self.assertEqual(t_plain.sites[0].transitions, Counter({1: 1}))
        self.assertEqual(t_plain.sites[1].transitions, Counter({0: 1}))

        # t_commit has committed results (excursion to b_edge does not commit)
        self.assertEqual(t_commit.atoms_trajectory, [[0], [0], [0]])
        self.assertEqual(t_commit.sites[0].transitions, Counter())

        # t_from_plain has only 2 frames
        self.assertEqual(t_from_plain.atoms_trajectory, [[0], [0]])

        # Caller's original sites and atoms were never modified
        self.assertEqual(sites[0].trajectory, [[99]])
        self.assertEqual(sites[0].contains_atoms, [99])
        self.assertEqual(sites[0].transitions, Counter({1: 7}))
        self.assertEqual(atoms[0].trajectory, [99])
        self.assertEqual(atoms[0].in_site, 99)
        self.assertEqual(atoms[0].committed_site, 99)
        self.assertEqual(atoms[0].most_recent_site, 99)
        self.assertEqual(atoms[0].species_string, "Li")
        self.assertEqual(t_plain.atoms[0].species_string, "Li")

    def test_site_newid_does_not_advance_and_indices_preserved_for_all_subclasses(self):
        """Copying sites in Trajectory.__init__ keeps original indices and does not advance Site._newid."""
        cases = [
            ("SphericalSite", [
                SphericalSite(frac_coords=np.array([0.2, 0.5, 0.5]), rcut=1.0, label="s0"),
                SphericalSite(frac_coords=np.array([0.8, 0.5, 0.5]), rcut=1.5, label="s1"),
            ]),
            ("VoronoiSite", [
                VoronoiSite(frac_coords=np.array([0.2, 0.5, 0.5]), label="v0"),
                VoronoiSite(frac_coords=np.array([0.8, 0.5, 0.5]), label="v1"),
            ]),
            ("DynamicVoronoiSite", [
                DynamicVoronoiSite(reference_indices=[0, 1], label="d0", reference_center=[0.2, 0.5, 0.5]),
                DynamicVoronoiSite(reference_indices=[2, 3], label="d1", reference_center=[0.8, 0.5, 0.5]),
            ]),
            ("PolyhedralSite", [
                PolyhedralSite(vertex_indices=[0, 1, 2, 3], label="p0", reference_center=[0.46, 0.5, 0.5]),
                PolyhedralSite(vertex_indices=[0, 1, 2, 4], label="p1", reference_center=[0.54, 0.5, 0.5]),
            ]),
        ]
        for name, sites in cases:
            with self.subTest(site_type=name):
                expected_indices = [s.index for s in sites]
                expected_labels = [s.label for s in sites]
                newid_before = Site._newid
                traj = Trajectory(sites=sites, atoms=[Atom(index=0)])
                self.assertEqual(Site._newid, newid_before)
                self.assertEqual([s.index for s in traj.sites], expected_indices)
                self.assertEqual([s.label for s in traj.sites], expected_labels)
                for orig, copied in zip(sites, traj.sites):
                    self.assertIsNot(orig, copied)
                    self.assertIs(type(orig), type(copied))

    def test_voronoi_site_copy_isolates_mutable_arrays(self):
        """VoronoiSite copies do not share frac_coords arrays with originals."""
        orig = VoronoiSite(frac_coords=np.array([0.2, 0.5, 0.5]), label="v")
        traj = Trajectory(sites=[orig], atoms=[Atom(index=0)])
        copied = traj.sites[0]
        self.assertIsNot(copied.frac_coords, orig.frac_coords)
        orig.frac_coords[0] = 0.9
        np.testing.assert_array_equal(copied.frac_coords, [0.2, 0.5, 0.5])

    def test_voronoi_site_copy_isolates_nested_mutable_coords(self):
        """VoronoiSite copies isolate nested mutable coords (list, tuple, object array)."""
        structure = Structure(self.lattice, ["Li"], [[0.15, 0.2, 0.3]])
        cases = [
            ("list_with_array", lambda: [np.array(0.1), 0.2, 0.3]),
            ("tuple_with_array", lambda: (np.array(0.1), 0.2, 0.3)),
            ("object_array", lambda: np.array([np.array(0.1), 0.2, 0.3], dtype=object)),
        ]
        for name, make_coords in cases:
            with self.subTest(variant=name):
                Site.reset_index()
                orig_sites = [
                    VoronoiSite(frac_coords=make_coords(), label="v0"),
                    VoronoiSite(frac_coords=np.array([0.4, 0.2, 0.3]), label="v1"),
                ]
                atoms = [Atom(index=0)]
                t1 = Trajectory(sites=orig_sites, atoms=atoms)
                t2 = Trajectory(sites=orig_sites, atoms=atoms)

                # Mutate the nested array inside t2's copied site in place
                t2.sites[0].frac_coords[0][...] = 0.65

                # Original and t1 are completely unaffected
                self.assertAlmostEqual(float(orig_sites[0].frac_coords[0]), 0.1)
                self.assertAlmostEqual(float(t1.sites[0].frac_coords[0]), 0.1)
                self.assertAlmostEqual(float(t2.sites[0].frac_coords[0]), 0.65)

                # t1 still assigns the atom at x=0.15 to site 0, whereas t2 assigns to site 1
                t1.append_timestep(structure, t=1)
                t2.append_timestep(structure, t=1)
                self.assertEqual(t1.atoms_trajectory, [[0]])
                self.assertEqual(t2.atoms_trajectory, [[1]])

    def test_dynamic_voronoi_site_copy_isolates_state_and_geometry(self):
        """DynamicVoronoiSite copies share no mutable arrays or lists during analysis."""
        coords = [
            [0.2, 0.5, 0.5], [0.4, 0.5, 0.5],
            [0.6, 0.5, 0.5], [0.8, 0.5, 0.5],
            [0.3, 0.5, 0.5],
        ]
        s1 = Structure(self.lattice, ["Re"] * 4 + ["O"], coords)
        coords_shifted = [
            [0.25, 0.5, 0.5], [0.45, 0.5, 0.5],
            [0.65, 0.5, 0.5], [0.85, 0.5, 0.5],
            [0.75, 0.5, 0.5],
        ]
        s2 = Structure(self.lattice, ["Re"] * 4 + ["O"], coords_shifted)

        orig_sites = [
            DynamicVoronoiSite(reference_indices=[0, 1], reference_center=[0.3, 0.5, 0.5]),
            DynamicVoronoiSite(reference_indices=[2, 3], reference_center=[0.7, 0.5, 0.5]),
        ]
        orig_atoms = [Atom(index=4)]

        t1 = Trajectory(sites=orig_sites, atoms=orig_atoms)
        t1.append_timestep(s1, t=1)
        t2 = Trajectory(sites=orig_sites, atoms=orig_atoms)
        t2.append_timestep(s2, t=1)

        # Originals never had _centre_coords calculated
        self.assertIsNone(orig_sites[0]._centre_coords)
        self.assertIsNone(orig_sites[1]._centre_coords)

        # t1 and t2 have distinct calculated centres and distinct trajectories
        np.testing.assert_allclose(t1.sites[0].centre, [0.3, 0.5, 0.5])
        np.testing.assert_allclose(t2.sites[0].centre, [0.35, 0.5, 0.5])
        self.assertEqual(t1.atoms_trajectory, [[0]])
        self.assertEqual(t2.atoms_trajectory, [[1]])

        # Mutating original reference_indices or reference_center does not affect copies
        self.assertIsNot(t1.sites[0].reference_indices, orig_sites[0].reference_indices)
        self.assertIsNot(t1.sites[0].reference_center, orig_sites[0].reference_center)
        orig_sites[0].reference_indices.append(99)
        orig_sites[0].reference_center[0] = 0.99
        self.assertEqual(t1.sites[0].reference_indices, [0, 1])
        np.testing.assert_allclose(t1.sites[0].reference_center, [0.3, 0.5, 0.5])

    def test_polyhedral_site_copy_isolates_state_and_geometry(self):
        """PolyhedralSite copies share no mutable arrays, triangles, or caches during analysis."""
        vertices = [
            (5.0, 5.0, 6.0), (5.0, 4.134, 4.5), (5.0, 5.866, 4.5),
            (3.4, 5.0, 5.0), (6.6, 5.0, 5.0),
        ]
        s_a = Structure(self.lattice, ["S"] * 5 + ["Li"],
                        vertices + [(4.6, 5.0, 5.0)], coords_are_cartesian=True)
        s_b = Structure(self.lattice, ["S"] * 5 + ["Li"],
                        [np.add(v, (0.0, 1.0, 0.0)) for v in vertices] + [(5.4, 6.0, 5.0)],
                        coords_are_cartesian=True)

        orig_sites = [
            PolyhedralSite(vertex_indices=[0, 1, 2, 3], reference_center=[0.46, 0.5, 0.5]),
            PolyhedralSite(vertex_indices=[0, 1, 2, 4], reference_center=[0.54, 0.5, 0.5]),
        ]
        orig_atoms = [Atom(index=5)]

        t1 = Trajectory(sites=orig_sites, atoms=orig_atoms)
        t1.append_timestep(s_a, t=1)

        # Build t2 from t1.sites (which already have _triangles, _vertex_coords, _planes, etc.)
        t2 = Trajectory(sites=t1.sites, atoms=t1.atoms)
        t2.append_timestep(s_b, t=1)

        # Originals untouched
        self.assertIsNone(orig_sites[0]._vertex_coords)
        self.assertIsNone(orig_sites[0]._triangles)
        self.assertEqual(orig_sites[0].trajectory, [])

        # t1 and t2 have distinct vertex coords, trajectories, and unshared mutable arrays
        self.assertEqual(t1.atoms_trajectory, [[0]])
        self.assertEqual(t2.atoms_trajectory, [[1]])
        self.assertIsNot(t1.sites[0].vertex_indices, t2.sites[0].vertex_indices)
        self.assertIsNot(t1.sites[0].reference_center, t2.sites[0].reference_center)
        self.assertIsNot(t1.sites[0]._triangles, t2.sites[0]._triangles)
        self.assertFalse(np.allclose(t1.sites[0].vertex_coords, t2.sites[0].vertex_coords))

        # Mutating original vertex_indices / reference_center / t1._triangles does not affect t2
        orig_sites[0].vertex_indices.append(99)
        orig_sites[0].reference_center[0] = 0.99
        t1_tri_before = t2.sites[0]._triangles.copy()
        t1.sites[0]._triangles[0, 0] = 999
        self.assertEqual(t2.sites[0].vertex_indices, [0, 1, 2, 3])
        np.testing.assert_allclose(t2.sites[0].reference_center, [0.46, 0.5, 0.5])
        np.testing.assert_array_equal(t2.sites[0]._triangles, t1_tri_before)


if __name__ == '__main__':
    unittest.main()
