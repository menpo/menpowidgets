.. _changelog:

Changelog
#########

For releases before 0.5.0 see the `GitHub releases <https://github.com/menpo/menpowidgets/releases>`_.

0.6.1 (2026/12/10)
------------------

**Upgrading from 0.6.0.** What can break your code, in one line each; the details
follow.

- **Python 3.11 or newer** (it was 3.10) (`#52`_).
- This release works with menpo 0.12.1 and 0.13, and is the first that works with
  menpo 0.13, menpofit 0.9 and menpo3d 0.11 (`#46`_).
- ``check_n_parameters`` returns a new list (it changed the one it was given), and
  ``visualize_patches``, ``visualize_patch_appearance_model`` and
  ``visualize_expert_ensemble`` no longer change the lists they are given
  (`#49`_, `#51`_).
- The model widgets say "components in use" where they said "active components"
  (`#46`_).

menpo 0.13 removes ``n_active_components`` from its PCA models (to use fewer
components a model is trimmed, ``trim_components(n)``). The widgets read it in 17 places,
to size their sliders and to show it. They now use the number of weights that the model's
``instance()`` takes, in every version of menpo: the number of active components while
menpo has them, ``n_components`` once they are gone (for menpofit's PDMs, that of their
``.model``). The info text says "components in use" instead of "active components".
This release works with menpo 0.12.1 and with menpo 0.13 (`#46`_).

**Python 3.11 or newer**, as for menpo 0.13 (`#52`_). CI tests Python 3.11 and 3.15, and runs ``mypy`` and ``ty`` (a second type checker) on each of them, against the types of menpo, menpofit and menpo3d master (`#53`_, `#55`_).

**Type annotations** (`#49`_). Every function of menpowidgets is annotated (92% of the parameters and 99% of the
return types; the rest are ``*args`` and ``**kwargs`` that pass through, and ipywidgets objects, which have no types) and
``mypy`` (``disallow_untyped_defs``) runs in CI against the types of menpo 0.13. ``check_n_parameters`` returns a new list
of ints (it used to change the list it was given, and to leave a ``None`` in the type), and ``visualize_patch_appearance_model``
and ``visualize_expert_ensemble`` no longer change the list of centres they are given.

**Fixed** (`#51`_). The border of the ``plot_graph`` and webcam widgets was written ``2px solid#A52A2A`` (no space), which
browsers ignore, so no border was drawn. ``LandmarkOptionsWidget`` took the default line and marker colours from
the number of groups instead of the number of labels of the first group. ``visualize_patches`` no longer changes the
lists of patches and centres it is given (a list of one set of centres was repeated in place).
``visualize_expert_ensemble`` given a list of centres raised an ``UnboundLocalError`` (it read the list it was
about to build).
``AxesLimitsWidget`` takes an ``int`` limit as a percentage, as it does a ``float`` (it was taken as a range and
failed). ``RendererOptionsWidget.tab_widget(i, cls)`` gives the options widget of a tab with its type.

The package ships ``py.typed`` (`#50`_): mypy and other type checkers use its annotations in the code that
uses it.

The model widgets are typed by the instances of the models (`#54`_), as menpo 0.13's PCA models are:
``visualize_shape_model_2d`` and ``_3d`` take a ``PCAModel`` of any kind of ``PointCloud`` (a ``PCAModel[TriMesh]``
too), ``visualize_appearance_model`` and ``visualize_patch_appearance_model`` one of any kind of ``Image``.

**Documentation.** The links go to the Menpo website's new address, https://menpo.github.io (`#47`_):
``menpo.org`` no longer serves it. The API documentation builds without a warning, and CI fails on any (`#57`_):
``RendererOptionsWidget``'s table of option tabs renders as a table, and ``Shape3DOptionsWidget``,
``Mesh3DOptionsWidget`` and ``Save3dFigureOptionsWidget`` have API pages. Module-level imports are at the top of
each file, which ``ruff`` checks (`#56`_).

Github Pull Requests
....................
- `#57`_ The docs build without a warning, and CI fails on any (@patricksnape)
- `#56`_ Module-level imports go at the top of the file (ruff E402) (@patricksnape)
- `#55`_ mypy reads menpo's own types (@patricksnape)
- `#54`_ Type the model widgets by the instances of the models (@patricksnape)
- `#53`_ Check the types against menpo, menpofit and menpo3d master (@patricksnape)
- `#52`_ Require Python 3.11; check types with ty and on every tested Python (@patricksnape)
- `#51`_ Fix widget borders, landmark default colours and visualize_patches mutation (@patricksnape)
- `#50`_ Ship ``py.typed``, so that type checkers use the annotations (@patricksnape)
- `#49`_ Annotate every function and check the types in CI (@patricksnape)
- `#47`_ Point the links at menpo.github.io (@patricksnape)
- `#46`_ Read the number of components a model uses, not n_active_components (@patricksnape)

.. _#46: https://github.com/menpo/menpowidgets/pull/46
.. _#47: https://github.com/menpo/menpowidgets/pull/47
.. _#49: https://github.com/menpo/menpowidgets/pull/49
.. _#50: https://github.com/menpo/menpowidgets/pull/50
.. _#51: https://github.com/menpo/menpowidgets/pull/51
.. _#52: https://github.com/menpo/menpowidgets/pull/52
.. _#53: https://github.com/menpo/menpowidgets/pull/53
.. _#54: https://github.com/menpo/menpowidgets/pull/54
.. _#55: https://github.com/menpo/menpowidgets/pull/55
.. _#56: https://github.com/menpo/menpowidgets/pull/56
.. _#57: https://github.com/menpo/menpowidgets/pull/57

0.6.0 (2026/11/21)
------------------

The 3D widgets (``visualize_meshes_3d``, ``visualize_shapes_3d``,
``visualize_landmarks_3d`` and the 3D parts of the model widgets) draw with
menpo3d's moderngl viewer instead of Mayavi. This needs **menpo3d >= 0.10**:

.. code-block:: console

    pip install "menpowidgets[menpo3d]"      # = menpo3d[viz_notebook]>=0.10

No Qt, Mayavi or ``%matplotlib qt`` is needed any more, and the 3D view is an
interactive widget in the browser (rotate, pan, zoom), also over SSH.

**New: a camera per item.** ``visualize_meshes_3d``, ``visualize_shapes_3d``
and ``visualize_landmarks_3d`` take ``per_mesh_camera``, ``per_shape_camera``
and ``per_landmarks_camera`` (default ``False``: one camera is shared while you
browse, as before). With ``True`` every item remembers its own view: rotate the
first mesh, step to the next and it starts at its own default framing, step
back and the first is as you left it.

**Breaking: the Mayavi-named widgets and options are renamed, with no aliases.**

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Before
     - After
   * - ``SaveMayaviFigureOptionsWidget``
     - ``Save3dFigureOptionsWidget``
   * - ``LineMayaviOptionsWidget``, ``MarkerMayaviOptionsWidget``, ``NumberingMayaviOptionsWidget``
     - ``Line3dOptionsWidget``, ``Marker3dOptionsWidget``, ``Numbering3dOptionsWidget``
   * - ``save_mayavi_figure``
     - ``save_3d_figure``
   * - option tabs ``lines_mayavi``, ``markers_mayavi``, ``numbering_mayavi``
     - ``lines_3d``, ``markers_3d``, ``numbering_3d``

The ``menpowidgets[mayavi]`` extra is gone.

Github Pull Requests
....................
- `#44`_ 3D widgets on menpo3d's moderngl viewer; rename the Mayavi-named widgets (@patricksnape)

.. _#44: https://github.com/menpo/menpowidgets/pull/44

0.5.0 (2026/11/19)
------------------

The first release built and published from GitHub Actions with PyPI trusted
publishing. It requires **Python 3.10 or newer** and **menpo >= 0.12.1**, and
was tested by running every widget in JupyterLab 4 (ipywidgets 8, ipykernel 7,
NumPy 2, Matplotlib 3.10 and 3.11).

**Fixed.**

- *Play did nothing on current Jupyter.* The animation loops used
  ``Kernel.do_one_iteration()``, which ipykernel 7 removed; they are now
  coroutines on the kernel's event loop, so Pause and Stop work. Figures drawn
  by an animation are now redrawn (an ``Output`` widget only receives figures
  drawn while the message that started the callback is being handled).
- ``webcam_widget`` only worked in the classic notebook; it is now an
  ``anywidget`` module that works in JupyterLab, Notebook 7 and VS Code.
- ``np.Inf`` (removed in NumPy 2) broke the shape model view; the colour map
  list offered ``spectral``, which Matplotlib removed; the legend and line width
  boxes allowed values that Matplotlib rejects.
- Tab labels were clipped, the logo was stretched in the ``plot_graph`` widget,
  the patch options moved around when a box was ticked, and the shape model
  parameter sliders only updated on release (they now update while dragging).

**Packaging.** ``pyproject.toml`` with ``setuptools-scm`` (the version comes from
the git tag) replaces ``setup.py`` and the vendored miniver, whose ``distutils``
import fails on Python 3.12 and newer. The dependencies are ``menpo``,
``ipywidgets>=8``, ``ipyevents>=2`` and ``anywidget`` (``nest-asyncio`` was
dropped). Extras: ``menpowidgets[menpofit]`` for the menpofit visualizations
and ``menpowidgets[menpo3d]`` for the 3D widgets. CI runs on Linux, macOS and
Windows with Python 3.10 and 3.14, and there is now a test suite that drives
every widget.

Github Pull Requests
....................
- `#42`_ Modernise: pyproject, GitHub Actions, trusted-publishing releases, and fixes found by testing every widget in JupyterLab (@patricksnape)

.. _#42: https://github.com/menpo/menpowidgets/pull/42
