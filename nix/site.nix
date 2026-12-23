{
  pkgs,
  mkProjectSite,
  landingWidget,
  root,
}: let
  inherit ((builtins.fromTOML (builtins.readFile (root + "/Cargo.toml"))).workspace.package) version;
  inherit (pkgs) lib;
  project = builtins.fromTOML (builtins.readFile (root + "/website/plinth-project.toml"));
  releaseIndex = "https://github.com/caniko/sorrel/releases";
  releaseError = message: throw "website/plinth-project.toml: ${message}";
  isRelease = text:
    builtins.match ".*github[.]com/caniko/sorrel/releases([/#?].*)?" (lib.toLower text) != null;
  releaseUrls = value:
    if builtins.isAttrs value
    then releaseUrls (builtins.attrValues value)
    else if builtins.isList value
    then lib.concatMap releaseUrls value
    else if builtins.isString value
    then let
      text =
        builtins.replaceStrings
        ["&#47;" "&#x2f;" "&#x2F;" "&#58;" "&#x3a;" "&#x3A;"]
        ["/" "/" "/" ":" ":" ":"]
        value;
      # Inspect both quoted and unquoted URLs inside inline HTML.
      tokens = builtins.filter builtins.isString (builtins.split ''[[:space:]"'<>]+'' text);
      urls = map (token: lib.removePrefix "href=" (lib.removePrefix "src=" token)) tokens;
    in
      if isRelease text && builtins.match "[[:space:]]*(https?://|//).*" (lib.toLower text) != null
      then [text]
      else builtins.filter isRelease urls
    else [];
  versionParts = v:
    builtins.match "(0|[1-9][0-9]*)[.](0|[1-9][0-9]*)[.](0|[1-9][0-9]*)(-(alpha|beta|rc)[.](0|[1-9][0-9]*))?" v;
  compareReleaseVersions = a: b: let
    # compareVersions orders "-rc" after the final release. Rank the
    # workflow's prerelease labels explicitly, then compare numeric components.
    key = v: let
      parts = versionParts v;
      channel = builtins.elemAt parts 4;
      ranks = {
        alpha = "0";
        beta = "1";
        rc = "2";
      };
      rank =
        if channel == null
        then "3"
        else ranks.${channel};
      number =
        if channel == null
        then "0"
        else builtins.elemAt parts 5;
    in
      if parts == null
      then releaseError "Invalid release version ${v}."
      else lib.concatStringsSep "." (lib.take 3 parts ++ [rank number]);
  in
    builtins.compareVersions (key a) (key b);
  # The baseline is the published 0.4.0 asset list; newer names follow
  # nix/release.nix and the uploads in .github/workflows/release.yml.
  releaseAssets = v: let
    native =
      ["sorrel-${v}.tar.gz"]
      ++ map (suffix: "sorrel-${v}-${suffix}")
      ([
          "x86_64.AppImage"
          "x86_64-linux.tar.gz"
          "aarch64-linux.tar.gz"
          "aarch64-darwin.tar.gz"
          "x86_64-windows.zip"
          "x86_64-windows.exe"
          "x86_64-windows-gui.exe"
        ]
        ++ lib.optionals (compareReleaseVersions v "0.4.0" > 0) [
          "aarch64-windows.zip"
          "aarch64-windows.exe"
          "aarch64-windows-gui.exe"
          "third-party-notices.zip"
        ]);
  in
    ["SHA256SUMS.txt" "SHA256SUMS.txt.minisig"]
    ++ map (platform: "sorrel_ephys-${v}-cp38-abi3-${platform}.whl") [
      "manylinux_2_34_x86_64"
      "manylinux_2_34_aarch64"
      "macosx_11_0_arm64"
      "win_amd64"
    ]
    ++ lib.concatMap (name: [name "${name}.cosign.bundle" "${name}.intoto.bundle"]) native;
  linkVersion = url: let
    match = builtins.match "https://github[.]com/caniko/sorrel/releases/(tag|download)/([^/]+)(/([^/]+))?" url;
    kind = builtins.elemAt match 0;
    v = builtins.elemAt match 1;
    filename = builtins.elemAt match 3;
  in
    if match == null || versionParts v == null || (kind == "tag") != (filename == null)
    then releaseError "Invalid Sorrel release URL: ${url}"
    else if compareReleaseVersions v "0.4.0" < 0
    then releaseError "Sorrel release links target ${v}, older than the supported baseline 0.4.0."
    else if filename != null && !builtins.elem filename (releaseAssets v)
    then releaseError "Unexpected asset for Sorrel ${v}: ${filename}"
    else v;
  urls = builtins.filter (url: url != releaseIndex && url != "${releaseIndex}/") (releaseUrls project);
  versions = lib.unique (map linkVersion urls);
  websiteVersion =
    if builtins.length versions != 1
    then releaseError "Expected one version across Sorrel release links; found ${lib.concatStringsSep ", " versions}."
    else if compareReleaseVersions (builtins.head versions) version > 0
    then releaseError "Sorrel release links target ${builtins.head versions}, newer than workspace version ${version}."
    else version;
  domain = "sorrel.beloda.co";
  posters = pkgs.runCommand "sorrel-traces" {} ''
    ${pkgs.nodejs}/bin/node ${root + "/website/poster.mjs"} ${landingWidget} "$out"
  '';
  website = mkProjectSite {
    pname = "sorrel-website";
    inherit domain;
    version = websiteVersion;
    configPath = root + "/website/plinth-project.toml";
    staticPaths =
      map (target: {
        source = root + "/${target}";
        inherit target;
      }) [
        "website/site.css"
        "website/platform.js"
        "website/studio.mjs"
        "website/beloda-mark.svg"
        "website/social.png"
        "website/fonts"
        "assets/showcase"
        "assets/icon/sorrel.svg"
      ]
      ++ [
        {
          source = posters;
          target = "website/posters";
        }
      ];
    widgets = {
      "sorrel-curation" = landingWidget;
    };
  };

  docs = pkgs.stdenv.mkDerivation {
    pname = "sorrel-docs";
    inherit version;
    src = pkgs.lib.fileset.toSource {
      inherit root;
      fileset = pkgs.lib.fileset.maybeMissing (root + "/docs");
    };
    nativeBuildInputs = [pkgs.mdbook];
    buildPhase = ''
      mdbook build docs
    '';
    installPhase = ''
      cp -r docs/book $out
    '';
  };

  site = pkgs.runCommand "sorrel-site" {} ''
    cp ${root + "/website/platform.js"} platform.js
    cp ${root + "/website/platform.test.cjs"} platform.test.cjs
    ${pkgs.nodejs}/bin/node platform.test.cjs ${website}
    mkdir -p $out
    cp -r ${website}/. $out/
    mkdir -p $out/docs
    cp -r ${docs}/* $out/docs/
    ${pkgs.python3}/bin/python3 - "$out" "${domain}" <<'PY'
    import os
    import sys
    import xml.etree.ElementTree as ET
    from pathlib import Path
    from urllib.parse import quote

    out_dir = Path(sys.argv[1])
    domain = sys.argv[2]
    sitemap_path = out_dir / "sitemap.xml"
    docs_dir = out_dir / "docs"

    if not sitemap_path.is_file():
        raise SystemExit(f"Missing sitemap.xml at {sitemap_path}")

    tree = ET.parse(sitemap_path)
    root = tree.getroot()

    if root.tag.startswith("{") and "}" in root.tag:
        ns = root.tag[1:].split("}", 1)[0]
        ET.register_namespace("", ns)
        qname = lambda local: f"{{{ns}}}{local}"
    else:
        qname = lambda local: local

    if root.tag != qname("urlset"):
        raise SystemExit(f"Unexpected sitemap root element: {root.tag}")

    existing = {
        loc.text.strip()
        for loc in root.findall(f".//{qname('loc')}")
        if loc.text and loc.text.strip()
    }

    rel_paths = sorted(
        (
            p.relative_to(docs_dir).as_posix()
            for p in docs_dir.rglob("*.html")
            if p.is_file() and p.name not in {"print.html", "404.html", "toc.html"}
        ),
        key=lambda r: "" if r == "index.html" else r,
    )

    base = f"https://{domain}/docs/"
    for rel in rel_paths:
        loc_url = base if rel == "index.html" else base + quote(rel, safe="/")
        if loc_url in existing:
            continue
        existing.add(loc_url)
        url_el = ET.SubElement(root, qname("url"))
        loc_el = ET.SubElement(url_el, qname("loc"))
        loc_el.text = loc_url

    ET.indent(tree, space="  ")
    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"

    tmp_path = out_dir / ".sitemap.xml.tmp"
    tmp_path.write_bytes(xml_bytes)
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, sitemap_path)

    reparsed = ET.parse(sitemap_path)
    if reparsed.getroot().tag != root.tag:
        raise SystemExit("Re-parsed sitemap root element mismatch")
    PY
  '';
in {
  inherit website docs site;
}
