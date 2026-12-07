"""Pinned documentation sources for the contradiction audit, and which of their files we keep."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ProjectSource:
    """One project's documentation at a pinned commit.

    `doc_root` is the documentation folder inside the repository ("." for a docs-only
    repository). `exclude` holds project-specific regexes, matched against the lowercase
    path relative to `doc_root`, on top of `GENERIC_EXCLUDE`. `keep` holds regexes for files
    that `GENERIC_EXCLUDE` would drop by mistake, such as a product feature named "governance";
    `exclude` and the transclusion check still apply to them.
    """

    name: str
    repo: str
    ref: str
    commit: str
    doc_root: str
    license: str
    exclude: tuple[str, ...] = ()
    keep: tuple[str, ...] = ()
    held_out: bool = False

    @property
    def sparse_patterns(self) -> tuple[str, ...]:
        root = "" if self.doc_root in ("", ".") else "/" + self.doc_root.strip("/")
        return (f"{root}/**/*.rst", f"{root}/**/*.md")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "repo": self.repo,
            "ref": self.ref,
            "commit": self.commit,
            "doc_root": self.doc_root,
            "license": self.license,
            "exclude": list(self.exclude),
            "keep": list(self.keep),
            "held_out": self.held_out,
        }


# Files that disagree with the rest of the documentation by design (paper, Appendix B.1),
# matched against the lowercase path relative to the doc root. The first match names the reason.
GENERIC_EXCLUDE: tuple[tuple[str, str], ...] = (
    ("tooling", r"(^|/)[._][^/]+/"),
    (
        "release_notes",
        r"(^|/)(release|releases|release[-_]?notes?|news|history)(/|\.|$)"
        r"|changelog|whats?[-_]?new|release[-_]policy",
    ),
    ("deprecation", r"deprecat"),
    ("roadmap_todo", r"roadmap|(^|/)todo|to-do"),
    ("migration", r"migrat|upgrad"),
    ("template", r"(^|/)_?templates?(/|\.|_|-|$)"),
    (
        "contributor_governance_license",
        r"contribut|governance|licen[cs]e|code[-_]of[-_]conduct|copyright|(^|/)authors|(^|/)credits",
    ),
)


# The sixteen projects of the ScaleMAS paper, each pinned to its development branch as of early December 2026,
# so that the corpus holds the newest prose, which models trained before then have not memorized (see
# `novelty.py`). The frozen instance's manifest records the commit of every project it was built from.
SOURCES: tuple[ProjectSource, ...] = (
    ProjectSource(
        name="numpy",
        repo="https://github.com/numpy/numpy.git",
        ref="main",
        commit="744cbe9133741f740da7a548d1ef6f873c4b0fcf",  # 2026-12-02
        doc_root="doc/source",
        license="BSD-3-Clause",
        # Contributor guide, and the deprecated numpy.distutils pages.
        exclude=(r"^dev/", r"distutils"),
    ),
    ProjectSource(
        name="sqlalchemy",
        repo="https://github.com/sqlalchemy/sqlalchemy.git",
        ref="main",
        commit="b0f97f56cc71a1ec96f39c76bdef36f453b81cc6",  # 2026-12-02
        doc_root="doc/build",
        license="MIT",
        # Changelogs, migration notes, and "what's new" pages.
        exclude=(r"^changelog/",),
    ),
    ProjectSource(
        name="kubernetes",
        repo="https://github.com/kubernetes/website.git",
        ref="main",
        commit="ae19af640ad446a7d50bc3ef19fb6fca3337aa4e",  # 2026-12-02
        doc_root="content/en/docs",
        license="CC-BY-4.0",
        # Generated and version-specific reference pages (API dumps, flags, feature gates, CVE feed),
        # and glossary entries, which are transcluded into other pages through shortcodes.
        exclude=(
            r"^reference/(command-line-tools-reference|glossary|kubernetes-api|config-api|issues-security|instrumentation)/",
            r"^reference/kubectl/generated/",
            r"^reference/(kubelet-api|external-api)/",
            r"^reference/setup-tools/kubeadm/generated/",
        ),
    ),
    ProjectSource(
        name="godot",
        repo="https://github.com/godotengine/godot-docs.git",
        ref="master",
        commit="1fe4f8030e9598e0c225f0e7a6c54b4b0ee96d67",  # 2026-12-01
        doc_root=".",
        license="CC-BY-3.0",
        # The class reference is generated from the engine source; engine development pages are contributor docs.
        exclude=(r"^classes/", r"^engine_details/(class_reference|development)/", r"^img/"),
        held_out=True,
    ),
    ProjectSource(
        name="cpython",
        repo="https://github.com/python/cpython.git",
        ref="main",
        commit="6ed9dc2ead6848620055d80408ec7bdc1a5d2b10",  # 2026-12-03
        doc_root="Doc",
        license="PSF-2.0",
        # Stubs of removed modules (listed in library/removed.rst), which are deprecation notices; the optparse
        # and Python 2 porting guides; Argument Clinic, now in the devguide; pages about the documentation
        # itself (its README, credits, and how to propose an edit); and a stub kept for old links.
        exclude=(
            r"^library/(removed|aifc|asynchat|asyncore|audioop|cgi|cgitb|chunk|crypt|distutils|imghdr|imp|mailcap"
            r"|msilib|nis|nntplib|ossaudiodev|pipes|smtpd|sndhdr|spwd|sunau|telnetlib|uu|xdrlib)\.rst$",
            r"^howto/(argparse-optparse|clinic|cporting|pyporting)\.rst$",
            r"^(readme|about|improve-page|improve-page-nojs|distributing/index)\.rst$",
        ),
    ),
    ProjectSource(
        name="docker",
        repo="https://github.com/docker/docs.git",
        ref="main",
        commit="8c7ac9f701a11587624e3701a364765a105281d2",  # 2026-12-03
        doc_root="content",
        license="Apache-2.0",
        # Fragments transcluded through Hugo's include shortcode; release notes the generic rule misses (old
        # Desktop versions, the platform, the Dockerfile frontend); the per-version Engine API pages and the
        # Extensions SDK reference, which are generated; the retired Compose file versions; and a page for bots.
        exclude=(
            r"^includes/",
            r"^manuals/desktop/previous-versions/",
            r"release-notes",
            r"^reference/api/(engine/version|extensions-sdk)/",
            r"^reference/compose-file/legacy-versions\.md$",
            r"^bot-detection\.md$",
        ),
        # Docker's AI Governance product and plan, organization seat licenses, and billing history, which the
        # generic rules take for governance, license, and release-history pages.
        keep=(
            r"^manuals/ai/governance/",
            r"^manuals/subscription-billing/plans/ai-governance\.md$",
            r"^manuals/accounts/organization/manage/manage-licenses\.md$",
            r"^manuals/subscription-billing/manage/history\.md$",
        ),
    ),
    ProjectSource(
        name="jax",
        repo="https://github.com/jax-ml/jax.git",
        ref="main",
        commit="f9032de3e6b3b41c617e735be9dc1809e807118e",  # 2026-12-03
        doc_root="docs",
        license="Apache-2.0",
        # The previous generation of the docs, which the leveled docs (101 to 601) rewrite, often sentence for
        # sentence, and which is no longer maintained: the pages listed in superseded.rst, their children, and a
        # few orphans, all marked nosearch. Also enhancement proposals, which record past designs; the
        # build-from-source and regression-bisecting guides of the contributor notes; and build READMEs.
        exclude=(
            r"^(superseded|jax-101|key-concepts|beginner_guide|multi_process|fault_tolerance|security"
            r"|distributed_data_loading|advanced_autodiff|debugging|transfer_guard|persistent_compilation_cache"
            r"|buffer_donation|benchmarking|profiling|device_memory_profiling|array_refs|external-callbacks|ffi"
            r"|gradient-checkpointing|aot|xla_flags|hijax_types|async_dispatch|concurrency|gpu_memory_allocation"
            r"|errors|jit-compilation|automatic-vectorization|automatic-differentiation|pytrees|random-numbers"
            r"|parallel|control-flow|tracing|stateful-computations|complex-differentiation|higher-order"
            r"|hijax_custom_derivatives|jacobian-vector-products)\.(md|rst)$",
            r"^notebooks/(thinking_in_jax|shard_map|layout|autodiff_cookbook|autodiff_remat|cute_dsl_jax"
            r"|neural_network_with_tfds_data|neural_network_and_data_loading|vmapped_log_probs"
            r"|custom_derivative_rules_for_python_code)\.md$",
            r"^(debugging|export|jep)/",
            r"^(developer|investigating_a_regression)\.md$",
            r"(^|/)readme\.md$",
        ),
    ),
    ProjectSource(
        name="linux",
        repo="https://github.com/torvalds/linux.git",
        ref="master",
        commit="007722b8211f7b34fdf21b1e6a9c32497633ea29",  # 2026-12-03
        doc_root="Documentation",
        license="GPL-2.0-only",
        # Translations, which repeat the English pages and lag behind them; the development-process,
        # maintainer, and documentation-writing guides (contributor pages); a fragment that conf.py
        # transcludes; porting guides, which describe API changes between versions; and a stub for moved docs.
        exclude=(
            r"^translations/",
            r"^(process|maintainer|doc-guide)/",
            r"^sphinx-includes/",
            r"^(filesystems|filesystems/iomap|driver-api/driver-model)/porting\.rst$",
            r"^infiniband/sysfs\.rst$",
        ),
        # Features named like migration guides: NUMA page migration, Xe's migrate engine, XFRM state migration.
        keep=(r"^mm/page_migration\.rst$", r"^gpu/xe/xe_migrate\.rst$", r"^networking/xfrm/xfrm_migrate_state\.rst$"),
    ),
    ProjectSource(
        name="llvm",
        repo="https://github.com/llvm/llvm-project.git",
        ref="main",
        commit="edd221892ab6db54cce1d5dada1bca06ae366a1a",  # 2026-12-03
        doc_root="llvm/docs",
        license="Apache-2.0 WITH LLVM-exception",
        # Pages on the project's process (contributing, review, coding conventions, CI, releases, governance,
        # conduct, the security group), proposals, documentation templates, the opaque-pointer and debug-record
        # migration guides, and stubs for moved or renamed pages.
        exclude=(
            r"^(aitoolpolicy|admintasks|buglifecycle|cibestpractices|codeofconduct|codereview|codingstandards"
            r"|developerpolicy|gettinginvolved|github|githubactionsrunners|gitrepositorypolicy|howtoaddabuilder"
            r"|howtoreleasellvm|meetupguidelines|myfirsttypofix|qualgroup|rfcprocess|releaseprocess|reportingguide"
            r"|responseguide|security|securitytransparencyreports|supportpolicy|amdgpu/developerguideline)\.(md|rst)$",
            r"^proposals/",
            r"^(markdownquickstarttemplate|sphinxquickstarttemplate|opaquepointers|removedisdebuginfo)\.(md|rst)$",
            r"^(memprof|systemlibrary|tablegenfundamentals|tutorial/langimpl\d+)\.(md|rst)$",
        ),
    ),
    ProjectSource(
        name="pandas",
        repo="https://github.com/pandas-dev/pandas.git",
        ref="main",
        commit="0a57c4bc40e7154c656339e0e0899b1162abb4d5",  # 2026-12-03
        doc_root="doc/source",
        license="BSD-3-Clause",
        # The rest of the contributor guide (maintainers, community, version policy, debugging C extensions,
        # and its index), beyond the contributing pages the generic rules catch; the pages on extending pandas,
        # its internals, and its Parquet metadata stay.
        exclude=(r"^development/(community|debugging_extensions|index|maintaining|policies)\.rst$",),
    ),
    ProjectSource(
        name="pytorch",
        repo="https://github.com/pytorch/pytorch.git",
        ref="main",
        commit="e09a3e4b75a0edfc8931f22d697ce83a2d30b64d",  # 2026-12-03
        doc_root="docs/source",
        license="BSD-3-Clause",
        # The community section (governance, maintainers, design principles, CI policy), the old torch.compile
        # troubleshooting page, which says it is outdated, and a redirect to the tutorials.
        exclude=(r"^community/", r"^torch\.compiler_troubleshooting_old\.md$", r"^notes/custom_operators\.md$"),
    ),
    ProjectSource(
        name="ray",
        repo="https://github.com/ray-project/ray.git",
        ref="master",
        commit="b7f7c5019ed87e364e1089c5a52737112dc37a70",  # 2026-12-03
        doc_root="doc/source",
        license="Apache-2.0",
        # The 404 page, and a file that only drives the generation of the Data API pages.
        exclude=(r"^404\.md$", r"^data/api/_autogen\.rst$"),
        # A RayService feature named like an upgrade guide.
        keep=(r"^kuberay/user-guides/rayservice-incremental-upgrade\.md$",),
    ),
    ProjectSource(
        name="scipy",
        repo="https://github.com/scipy/scipy.git",
        ref="main",
        commit="a93ee3955abc2f447d12fcca5165329bf667cd01",  # 2026-12-03
        doc_root="doc/source",
        license="BSD-3-Clause",
        # Contributor guide, as for NumPy, which here also holds the build guides and the API design notes.
        exclude=(r"^dev/",),
    ),
    ProjectSource(
        name="scikit-learn",
        repo="https://github.com/scikit-learn/scikit-learn.git",
        ref="main",
        commit="e213c56955eb9ca1dd238837f6b3e18cb8586d13",  # 2026-12-03
        doc_root="doc",
        license="BSD-3-Clause",
        # Developer's guide (contributor pages); the about page with the team lists it includes, and the
        # institutional-support page (people, governance, funding); and the READMEs of the doc, logo, and image
        # folders.
        exclude=(
            r"^developers/",
            r"^(about|maintainers|maintainers_emeritus|communication_team|communication_team_emeritus"
            r"|documentation_team|institutional_support)\.rst$",
            r"readme",
        ),
    ),
    ProjectSource(
        name="sympy",
        repo="https://github.com/sympy/sympy.git",
        ref="master",
        commit="d8cd966f641d900f63cd0b2c7c56796bfcf263d3",  # 2026-12-03
        doc_root="doc/src",
        license="BSD-3-Clause",
        # The generic rules catch the contributor guide and the deprecation pages, and nothing else needs to go.
    ),
    ProjectSource(
        name="transformers",
        repo="https://github.com/huggingface/transformers.git",
        ref="main",
        commit="5b1ef7b865c9eae9060927d22c7efe05e58e577c",  # 2026-12-03
        doc_root="docs/source/en",
        license="Apache-2.0",
        # English only, since the other languages translate it and lag behind. Excluded: the "Contribute"
        # section of the table of contents (adding models and processors, model rules, docstrings, tests,
        # pull-request checks).
        exclude=(
            r"^(add_audio_processing_components|add_new_model|add_vision_processing_components|auto_docstring"
            r"|model_output_tracing|modeling_rules|modular_transformers|multimodal_processing|pr_checks|testing)\.md$",
        ),
    ),
)


def source_by_name(name: str) -> ProjectSource:
    for src in SOURCES:
        if src.name == name:
            return src
    raise KeyError(f"Unknown project {name!r}; known: {', '.join(s.name for s in SOURCES)}")


def select_sources(names: str | None) -> tuple[ProjectSource, ...]:
    """Parse a comma-separated project list ("all" or empty means every source)."""
    if not names or names.strip().lower() == "all":
        return SOURCES
    return tuple(source_by_name(n.strip()) for n in names.split(",") if n.strip())


def exclusion_reason(doc_rel_path: str, src: ProjectSource) -> str | None:
    """Why a file is dropped, or None if it is kept. `doc_rel_path` is relative to the doc root."""
    p = doc_rel_path.replace("\\", "/").lower()
    if not any(re.search(pattern, p) for pattern in src.keep):
        for reason, pattern in GENERIC_EXCLUDE:
            if re.search(pattern, p):
                return reason
    for pattern in src.exclude:
        if re.search(pattern, p):
            return "project_specific"
    return None
