from typing import Optional

from edgecase._arguments import check_module

# Sequential color schemes (single-hue, multi-hue)
# Good for continuous data, ordered data
SEQUENTIAL_PALETTES = {
    # Blues
    "Blues": [
        "#f7fbff",
        "#deebf7",
        "#c6dbef",
        "#9ecae1",
        "#6baed6",
        "#4292c6",
        "#2171b5",
        "#08519c",
        "#08306b",
    ],
    "BuGn": [
        "#f7fcfd",
        "#e5f5f9",
        "#ccece6",
        "#99d8c9",
        "#66c2a4",
        "#41ae76",
        "#238b45",
        "#006d2c",
        "#00441b",
    ],
    "BuPu": [
        "#f7fcfd",
        "#e0ecf4",
        "#bfd3e6",
        "#9ebcda",
        "#8c96c6",
        "#8c6bb1",
        "#88419d",
        "#810f7c",
        "#4d004b",
    ],
    "GnBu": [
        "#f7fcf0",
        "#e0f3db",
        "#ccebc5",
        "#a8ddb5",
        "#7bccc4",
        "#4eb3d3",
        "#2b8cbe",
        "#0868ac",
        "#084081",
    ],
    "Greens": [
        "#f7fcf5",
        "#e5f5e0",
        "#c7e9c0",
        "#a1d99b",
        "#74c476",
        "#41ab5d",
        "#238b45",
        "#006d2c",
        "#00441b",
    ],
    "Greys": [
        "#ffffff",
        "#f0f0f0",
        "#d9d9d9",
        "#bdbdbd",
        "#969696",
        "#737373",
        "#525252",
        "#252525",
        "#000000",
    ],
    "Oranges": [
        "#fff5eb",
        "#fee6ce",
        "#fdd0a2",
        "#fdae6b",
        "#fd8d3c",
        "#f16913",
        "#d94801",
        "#a63603",
        "#7f2704",
    ],
    "OrRd": [
        "#fff7ec",
        "#fee8c8",
        "#fdd49e",
        "#fdbb84",
        "#fc8d59",
        "#ef6548",
        "#d7301f",
        "#b30000",
        "#7f0000",
    ],
    "PuBu": [
        "#fff7fb",
        "#ece7f2",
        "#d0d1e6",
        "#a6bddb",
        "#74a9cf",
        "#3690c0",
        "#0570b0",
        "#045a8d",
        "#023858",
    ],
    "PuBuGn": [
        "#fff7fb",
        "#ece2f0",
        "#d0d1e6",
        "#a6bddb",
        "#67a9cf",
        "#3690c0",
        "#02818a",
        "#016c59",
        "#014636",
    ],
    "PuRd": [
        "#f7f4f9",
        "#e7e1ef",
        "#d4b9da",
        "#c994c7",
        "#df65b0",
        "#e7298a",
        "#ce1256",
        "#980043",
        "#67001f",
    ],
    "Purples": [
        "#fcfbfd",
        "#efedf5",
        "#dadaeb",
        "#bcbddc",
        "#9e9ac8",
        "#807dba",
        "#6a51a3",
        "#54278f",
        "#3f007d",
    ],
    "RdPu": [
        "#fff7f3",
        "#fde0dd",
        "#fcc5c0",
        "#fa9fb5",
        "#f768a1",
        "#dd3497",
        "#ae017e",
        "#7a0177",
        "#49006a",
    ],
    "Reds": [
        "#fff5f0",
        "#fee0d2",
        "#fcbba1",
        "#fc9272",
        "#fb6a4a",
        "#ef3b2c",
        "#cb181d",
        "#a50f15",
        "#67000d",
    ],
    "YlGn": [
        "#ffffe5",
        "#f7fcb9",
        "#d9f0a3",
        "#addd8e",
        "#78c679",
        "#41ab5d",
        "#238443",
        "#006837",
        "#004529",
    ],
    "YlGnBu": [
        "#ffffd9",
        "#edf8b1",
        "#c7e9b4",
        "#7fcdbb",
        "#41b6c4",
        "#1d91c0",
        "#225ea8",
        "#253494",
        "#081d58",
    ],
    "YlOrBr": [
        "#ffffe5",
        "#fff7bc",
        "#fee391",
        "#fec44f",
        "#fe9929",
        "#ec7014",
        "#cc4c02",
        "#993404",
        "#662506",
    ],
    "YlOrRd": [
        "#ffffcc",
        "#ffeda0",
        "#fed976",
        "#feb24c",
        "#fd8d3c",
        "#fc4e2a",
        "#e31a1c",
        "#bd0026",
        "#800026",
    ],
}

# Diverging color schemes
# Good for data with a meaningful midpoint (e.g., positive/negative)
DIVERGING_PALETTES = {
    "BrBG": [
        "#8c510a",
        "#bf812d",
        "#dfc27d",
        "#f6e8c3",
        "#f5f5f5",
        "#c7eae5",
        "#80cdc1",
        "#35978f",
        "#01665e",
    ],
    "PiYG": [
        "#c51b7d",
        "#de77ae",
        "#f1b6da",
        "#fde0ef",
        "#f7f7f7",
        "#e6f5d0",
        "#b8e186",
        "#7fbc41",
        "#4d9221",
    ],
    "PRGn": [
        "#762a83",
        "#9970ab",
        "#c2a5cf",
        "#e7d4e8",
        "#f7f7f7",
        "#d9f0d3",
        "#a6dba0",
        "#5aae61",
        "#1b7837",
    ],
    "PuOr": [
        "#b35806",
        "#e08214",
        "#fdb863",
        "#fee0b6",
        "#f7f7f7",
        "#d8daeb",
        "#b2abd2",
        "#8073ac",
        "#542788",
    ],
    "RdBu": [
        "#b2182b",
        "#d6604d",
        "#f4a582",
        "#fddbc7",
        "#f7f7f7",
        "#d1e5f0",
        "#92c5de",
        "#4393c3",
        "#2166ac",
    ],
    "RdGy": [
        "#b2182b",
        "#d6604d",
        "#f4a582",
        "#fddbc7",
        "#ffffff",
        "#e0e0e0",
        "#bababa",
        "#878787",
        "#4d4d4d",
    ],
    "RdYlBu": [
        "#d73027",
        "#f46d43",
        "#fdae61",
        "#fee090",
        "#ffffbf",
        "#e0f3f8",
        "#abd9e9",
        "#74add1",
        "#4575b4",
    ],
    "RdYlGn": [
        "#d73027",
        "#f46d43",
        "#fdae61",
        "#fee08b",
        "#ffffbf",
        "#d9ef8b",
        "#a6d96a",
        "#66bd63",
        "#1a9850",
    ],
    "Spectral": [
        "#d53e4f",
        "#f46d43",
        "#fdae61",
        "#fee08b",
        "#ffffbf",
        "#e6f598",
        "#abdda4",
        "#66c2a5",
        "#3288bd",
    ],
}

# Qualitative color schemes
# Good for categorical data with no inherent order
QUALITATIVE_PALETTES = {
    "Accent": [
        "#7fc97f",
        "#beaed4",
        "#fdc086",
        "#ffff99",
        "#386cb0",
        "#f0027f",
        "#bf5b17",
        "#666666",
    ],
    "Dark2": [
        "#1b9e77",
        "#d95f02",
        "#7570b3",
        "#e7298a",
        "#66a61e",
        "#e6ab02",
        "#a6761d",
        "#666666",
    ],
    "Paired": [
        "#a6cee3",
        "#1f78b4",
        "#b2df8a",
        "#33a02c",
        "#fb9a99",
        "#e31a1c",
        "#fdbf6f",
        "#ff7f00",
        "#cab2d6",
        "#6a3d9a",
        "#ffff99",
        "#b15928",
    ],
    "Pastel1": [
        "#fbb4ae",
        "#b3cde3",
        "#ccebc5",
        "#decbe4",
        "#fed9a6",
        "#ffffcc",
        "#e5d8bd",
        "#fddaec",
        "#f2f2f2",
    ],
    "Pastel2": [
        "#b3e2cd",
        "#fdcdac",
        "#cbd5e8",
        "#f4cae4",
        "#e6f5c9",
        "#fff2ae",
        "#f1e2cc",
        "#cccccc",
    ],
    "Set1": [
        "#e41a1c",
        "#377eb8",
        "#4daf4a",
        "#984ea3",
        "#ff7f00",
        "#ffff33",
        "#a65628",
        "#f781bf",
        "#999999",
    ],
    "Set2": [
        "#66c2a5",
        "#fc8d62",
        "#8da0cb",
        "#e78ac3",
        "#a6d854",
        "#ffd92f",
        "#e5c494",
        "#b3b3b3",
    ],
    "Set3": [
        "#8dd3c7",
        "#ffffb3",
        "#bebada",
        "#fb8072",
        "#80b1d3",
        "#fdb462",
        "#b3de69",
        "#fccde5",
        "#d9d9d9",
        "#bc80bd",
        "#ccebc5",
        "#ffed6f",
    ],
    # Tableau 10, the default of `plot()`
    "tableau": [
        "#4e79a7",
        "#f28e2c",
        "#e15759",
        "#76b7b2",
        "#59a14f",
        "#edc949",
        "#af7aa1",
        "#ff9da7",
        "#9c755f",
        "#bab0ab",
    ],
    # Matplotlib's tab10, the default of `Graph.colorize_node_attrs()`
    "default": [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ],
    # Set1, Pastel1 and Dark2, made up to ten colors from Set2 and Set3
    "vibrant": [
        "#e41a1c",
        "#377eb8",
        "#4daf4a",
        "#984ea3",
        "#ff7f00",
        "#ffff33",
        "#a65628",
        "#f781bf",
        "#999999",
        "#66c2a5",
    ],
    "pastel": [
        "#fbb4ae",
        "#b3cde3",
        "#ccebc5",
        "#decbe4",
        "#fed9a6",
        "#ffffcc",
        "#e5d8bd",
        "#fddaec",
        "#f2f2f2",
        "#8dd3c7",
    ],
    "dark": [
        "#1b9e77",
        "#d95f02",
        "#7570b3",
        "#e7298a",
        "#66a61e",
        "#e6ab02",
        "#a6761d",
        "#666666",
        "#8da0cb",
        "#fc8d62",
    ],
}

# Viridis color scales (perceptually uniform, colorblind-friendly)
VIRIDIS_PALETTES = {
    "viridis": [
        "#440154",
        "#482777",
        "#3e4989",
        "#31688e",
        "#26828e",
        "#1f9e89",
        "#35b779",
        "#6ece58",
        "#b5de2b",
        "#fde725",
    ],
    "magma": [
        "#000004",
        "#180f3d",
        "#451077",
        "#721f81",
        "#9e2f7f",
        "#cd4071",
        "#f1605d",
        "#fd9668",
        "#feca8d",
        "#fcfdbf",
    ],
    "inferno": [
        "#000004",
        "#1b0c41",
        "#4a0c6b",
        "#781c6d",
        "#a52c60",
        "#cf4446",
        "#ed6925",
        "#fb9b06",
        "#f7d13d",
        "#fcffa4",
    ],
    "plasma": [
        "#0d0887",
        "#47039f",
        "#7301a8",
        "#9c179e",
        "#bd3786",
        "#d8576b",
        "#ed7953",
        "#fb9f3a",
        "#fdca26",
        "#f0f921",
    ],
    "cividis": [
        "#00224e",
        "#123570",
        "#3b496c",
        "#575d6d",
        "#707173",
        "#8a8678",
        "#a69c75",
        "#c4b56c",
        "#e1ce55",
        "#fde725",
    ],
}

# Combined palette dictionary for easy lookup
COLOR_PALETTES = {
    **SEQUENTIAL_PALETTES,
    **DIVERGING_PALETTES,
    **QUALITATIVE_PALETTES,
    **VIRIDIS_PALETTES,
}

# Palette categories for documentation
PALETTE_CATEGORIES = {
    "sequential": list(SEQUENTIAL_PALETTES.keys()),
    "diverging": list(DIVERGING_PALETTES.keys()),
    "qualitative": list(QUALITATIVE_PALETTES.keys()),
    "viridis": list(VIRIDIS_PALETTES.keys()),
}


def get_palette(name: str) -> list[str]:
    """
    Get the colors of a palette.

    A palette is a list of colors, in the order `Graph.plot()` and `Graph.colorize_node_attrs()`
    give them to an attribute's values: the first color to the first value in sorted order, the
    second to the second, and so on. `list_palettes()` lists the palettes, with a swatch of each.

    Parameters
    ----------
    name
        The name of the palette, such as `"Set2"`, `"Blues"`, `"RdBu"` or `"viridis"`. Names are
        case-sensitive.

    Returns
    -------
    list[str]
        The palette's colors as hex strings, such as `"#66c2a5"`. The list is a copy, so changing
        it leaves the palette as it is.

    Raises
    ------
    ValueError
        If there is no palette called `name`.

    See Also
    --------
    list_palettes : Lists the palettes, optionally those of one category.
    Graph.colorize_node_attrs : Stores a palette's colors, or any list of colors, as a node
        attribute.
    Graph.plot : Draws the graph, coloring groups of nodes with `palette=`.

    Examples
    --------
    The eight colors of `"Set2"`:

    ```{python}
    import edgecase as ec

    ec.get_palette("Set2")
    ```

    ### The colors of a drawing

    `plot()` gives a palette's colors to an attribute's values in sorted order, as long as there
    are no more values than colors. The karate club's two factions are 1, Mr. Hi's, and 2, John
    A.'s, so with `"Set2"` they take its first two colors:

    ```{python}
    karate = ec.karate_club()
    factions = karate.get_node_df()["faction"].unique().sort().to_list()
    dict(zip(factions, ec.get_palette("Set2")))
    ```

    Those are the colors of the drawing, for a figure or table made elsewhere to match:

    ```{python}
    karate.plot(color_by="faction", palette="Set2", seed=1)
    ```

    ### Part of a palette

    A sequential palette starts near white, which hardly shows on a white page, and its
    neighboring steps are close. `colorize_node_attrs()` takes a list of colors as well as a
    name, so a slice of the palette can leave out the palest steps and keep every other one of
    the rest. The club's coreness runs from 1 to 4, and four steps of `"Blues"` make a node
    darker the deeper it lies in the club's cores:

    ```{python}
    karate.coreness()
    blues = ec.get_palette("Blues")[2::2]
    karate.colorize_node_attrs("coreness", palette=blues)
    karate.plot(color_by="color", seed=1)
    ```
    """
    if name in COLOR_PALETTES:
        return list(COLOR_PALETTES[name])
    raise ValueError(
        f"Unknown palette '{name}'. Available palettes: {', '.join(sorted(COLOR_PALETTES.keys()))}"
    )


def list_palettes(category: Optional[str] = None) -> list[str]:
    """
    List the color palettes, optionally those of one category.

    ![The palettes](../assets/graphs/list-palettes.light.svg){.lightbox fig-alt="Swatches of the 45 palettes in their four categories, each palette a row of squares, one per color, after its name. The 18 sequential palettes, such as Blues and YlOrRd, run from a pale to a dark color in nine steps. The 9 diverging ones, such as RdBu and Spectral, run between two hues through a light middle in nine steps. The 13 qualitative ones are sets of distinct colors: 8 in Accent, Dark2, Pastel2 and Set2, 9 in Pastel1 and Set1, 10 in dark, default, pastel, tableau and vibrant, and 12 in Paired and Set3. The 5 viridis ones, viridis, magma, inferno, plasma and cividis, run from dark to light in ten steps." width="100%"}

    The palettes are the colors that `palette=` names, in `Graph.plot()` and
    `Graph.colorize_node_attrs()`. They fall into four categories:

    - `"sequential"`: the ColorBrewer scales of one or more hues, from light to dark, such as
      `"Blues"` and `"YlOrRd"`, for ordered values.
    - `"diverging"`: the ColorBrewer scales of two hues meeting at a light middle, such as
      `"RdBu"` and `"Spectral"`, for values on either side of a midpoint.
    - `"qualitative"`: distinct colors with no order, for groups such as communities. These
      are the ColorBrewer sets, such as `"Set2"` and `"Paired"`, and `"tableau"` (the default
      of `plot()`), `"default"` (the default of `colorize_node_attrs()`), `"vibrant"`,
      `"pastel"` and `"dark"`.
    - `"viridis"`: the perceptually uniform scales `"viridis"`, `"magma"`, `"inferno"`,
      `"plasma"` and `"cividis"`, which also read in grayscale and with color blindness.

    A palette gives its colors to groups in order, and repeats them when there are more groups
    than colors, so only a palette with at least as many colors as there are groups gives each
    group a color of its own. `plot()` colors numeric values with scales of its own, set by
    `color_scale=`, not with a palette. `get_palette()` returns the colors of a palette.

    Parameters
    ----------
    category
        The category to list: `"sequential"`, `"diverging"`, `"qualitative"` or `"viridis"`. If
        `None` (default), every palette is listed.

    Returns
    -------
    list[str]
        The names of the palettes, sorted, so the capitalized names (the ColorBrewer ones) come
        first.

    Raises
    ------
    ValueError
        If `category` isn't one of the four categories.

    See Also
    --------
    get_palette : Gets the colors of a palette.
    Graph.plot : Draws the graph, coloring groups of nodes with `palette=`.
    Graph.colorize_node_attrs : Stores a palette's colors as a node attribute.

    Examples
    --------
    The palettes of one category:

    ```{python}
    import edgecase as ec

    ec.list_palettes("qualitative")
    ```

    There are 45 palettes in all:

    ```{python}
    len(ec.list_palettes())
    ```

    ### Enough colors for every conference

    The 115 teams of `football()` play in 11 conferences, and five are independents, so their
    `conference` attribute has 12 values. Only the qualitative palettes of 12 colors or more
    give each one a color of its own:

    ```{python}
    football = ec.football()
    groups = football.get_node_df()["conference"].n_unique()
    [
        name
        for name in ec.list_palettes("qualitative")
        if len(ec.get_palette(name)) >= groups
    ]
    ```

    `"Paired"` and `"Set3"`, both with 12 colors. With `"Set3"`, the conferences are the
    clusters of the drawing:

    ```{python}
    football.plot(
        color_by="conference", palette="Set3", show_labels=False, seed=1
    )
    ```

    [Aesthetics](../user-guide/aesthetics.qmd#palettes) describes how `plot()` uses the
    palettes.
    """
    if category is None:
        return sorted(COLOR_PALETTES.keys())
    if category in PALETTE_CATEGORIES:
        return sorted(PALETTE_CATEGORIES[category])
    raise ValueError(
        f"Unknown category '{category}'. Available categories: {', '.join(PALETTE_CATEGORIES.keys())}"
    )


check_module(__name__)
