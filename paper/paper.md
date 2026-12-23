---
title: "Sorrel: Replaying manual decisions in extracellular spike sorting"
tags:
  - Rust
  - Python
  - electrophysiology
  - spike sorting
  - manual curation
  - neuroscience
authors:
  - name: Can H. Tartanoglu
    corresponding: true
    orcid: "0000-0001-5167-0678"
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 20 December 2026
bibliography: paper.bib
# Inara passes a structured author to Pandoc's HTML template, which prints
# "true" instead of a byline. Use a linked byline for HTML only.
subtitle: '`<a rel="author" href="https://orcid.org/0000-0001-5167-0678">Can H. Tartanoglu</a>`{=html}'
header-includes: |
  <style>#title-block-header .subtitle:has(a[rel="author"]) + .author { display: none; }</style>
---

# Summary

An electrode near several neurons records a mixture of electrical signals. Spike sorting assigns brief pulses in that mixture to groups, each thought to represent one neuron. A sorter may divide a single neuron’s pulses between two groups or combine pulses from different neurons. A researcher who corrects these assignments changes the observations available for every subsequent analysis.

Sorrel lets researchers inspect the signals, revise the groups and trace how they reached a decision. For example, a researcher can merge two groups, inspect the combined sequence of pulses and undo the merge to try a different grouping. A colleague can then examine the edits rather than infer them from the final labels. Sorrel provides a desktop application, command-line tools and a Python interface to the same Rust curation software.

# Statement of need

Electrophysiologists often have to decide whether two groups represent one neuron whose waveform changed during a recording. Automated sorters such as Kilosort4 produce candidate assignments [@Pachitariu2024]. Benchmarks compare those assignments with known events [@Magland2020], but a new recording rarely has such a reference. Curators instead examine waveform shape, amplitude and intervals between spikes [@Hill2011]. They need to relate a judgement made in a plot to the individual events that a downstream script will count.

For example, after a merge the curator can look for pairs of spikes closer together than the time a neuron needs to recover. A surplus of such pairs can argue against the merge. Keeping the original groups available makes it possible to reconsider that decision.

A list of spike times alone cannot always identify those events. Two channels can register different spikes during the same sampling interval. A split that moves the first of two tied rows can therefore change meaning when another program orders those rows differently.

# State of the field

Phy supports interactive inspection and editing of spike clusters [@Rossant2016]. In a mutable Phy directory, `spike_clusters.npy` and `cluster_group.tsv` describe assignments and labels. Those files alone do not tell a second curator which merge was undone. SpikeInterface provides a common framework for sorting and analysis [@Buccino2020] and can apply sequences of curation steps. Neurodata Without Borders (NWB) containers store neurophysiology data, including unit spike times, for exchange and reuse [@Rubel2022].

Sorrel reads these formats rather than requiring a laboratory to convert its archive. Adding another export format to an existing viewer would leave the ordering problem unresolved. Sorrel instead keeps an editable history alongside the input, uses it for both interactive and scripted work, and identifies decisions that cannot safely travel through a particular exchange format.

# Software design

In Sorrel 0.6.0, `sorrel-io` supplies data readers and `sorrel-data` implements a session parameterized by the reader. A curator can open a SpikeInterface `SortingAnalyzer` binary folder with `sorrel.Session.open` in Python. The underlying Rust session represents edits as commands. For instance, moving part of a group into another group combines a split and a merge in one undoable operation when re-homing a fragment.

The native binary journal stores edits as nodes with a parent, actor and timestamp. Undo changes the current node. Editing from there preserves the previous branch at the cost of retaining records that no longer contribute to the current result. The derived-data cache can be rebuilt; it is not the record of those decisions.

# Architecture and deterministic bundle algebra

For recordings with a fitted signal model, a curator can compare the recorded voltage with the model and inspect the residual, the difference between them. Python’s `sorrel.open_bundle` returns a `BundleSession`. In Rust, `sorrel_data::open_janus` opens the baseline and `sorrel_data::seed_janus` loads events and replays the journal. The reader accepts `janus-bundle/v1`, not v2, and verifies SHA-256 digests of the event arrays and templates.

Changing a unit label leaves the fitted signal alone. A request to delete an event, by contrast, can remain pending without changing the fit. A connected refitter can return replacement events for a bounded window. Sorrel records the result as an `ApplyRefitPatch`, so replay uses the recorded events without running the fit again. Saving `curation_journal.jsonl` writes the applied path, not the entire branching history.

# Quality control and reproducibility

Consider merging two units and then splitting only some rows at a shared sample. Sorrel orders ties by original slot, while SpikeInterface can retain input order. If the tied rows come from different original units, Sorrel marks the structural export `sorrel_unrepresentable`. Saving still succeeds, but `sorrel.read_curation` raises an error. Moving the whole tied block avoids this ambiguity. On import, an already empty merge source contributes neither spikes nor tags.

# Research impact statement

The Janus spike-sorting workflow uses Sorrel to test whether curation survives a round trip through a fitted recording. Release verification ran three integration tests with the published `sorrel-ephys` 0.6.0 Linux wheel. One compared reconstructed and native residuals on synthetic bursts and overlapping spikes, requiring relative error below 0.0001. Another replayed a mixed edit history including a live refit. These tests establish interoperability on controlled inputs, not accuracy on biological recordings.

Sorrel 0.6.0 archive DOI: 10.5281/zenodo.25547320

# AI usage disclosure

OpenAI Codex (GPT-6.3 Astra) revised the manuscript and bibliography and generated submission metadata, validation code and tests. Checks compared the text with tagged source, release records and bibliographic metadata.

Coding assistants (Claude, Codex, and Gemini models) were used during software, documentation, and test development. The human author made all architectural and scientific design decisions and reviewed, edited, and validated all code, tests, documentation, and manuscript text.

# Acknowledgements

The author thanks community contributors, including GitHub user dejanica for Neuralynx reader and cluster-labelling contributions. No external funding or sponsor supported this work. The author declares no competing interests.

# References
