#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
commit="$(git -C "$project_root" rev-parse HEAD)"
short_commit="${commit:0:7}"
output_dir="${WLW_SIF_DIR:-$project_root/sif}"
builder_image="${WLW_SIF_BUILDER_IMAGE:-ghcr.io/apptainer/apptainer:1.4.3@sha256:14f6545f9175f8dd68a096960504374455ae7e18cdb61d327cb13422d5c10354}"
build_docker="${WLW_BUILD_DOCKER_IMAGES:-1}"
overwrite="${WLW_SIF_OVERWRITE:-0}"

mkdir -p "$output_dir"
temporary_parent="${WLW_SIF_TMPDIR:-/tmp}"
build_temp="$(mktemp -d "$temporary_parent/wlw-sif-build.XXXXXX")"
trap 'rm -rf -- "$build_temp"' EXIT

components=(person-a person-b person-c person-d person-e)
versions=(0.11.0 0.5.1 0.5.0 2.3.1 1.2.0)
dockerfiles=(
  components/person_a/Dockerfile
  components/person_b/Dockerfile
  components/person_c/Dockerfile
  components/person_d/Dockerfile
  components/person_e/Dockerfile
)

if [[ "$build_docker" == "1" ]]; then
  for index in "${!components[@]}"; do
    component="${components[$index]}"
    version="${versions[$index]}"
    source_tag="wlw/$component:$version-sif-source-$short_commit"
    docker build \
      --file "$project_root/${dockerfiles[$index]}" \
      --tag "$source_tag" \
      "$project_root"
  done
elif [[ "$build_docker" != "0" ]]; then
  echo "WLW_BUILD_DOCKER_IMAGES must be 0 or 1" >&2
  exit 2
fi

printf 'component\tversion\tgit_commit\tdocker_image_id\tsif_file\n' \
  > "$output_dir/BUILD_MANIFEST.tsv"

for index in "${!components[@]}"; do
  component="${components[$index]}"
  version="${versions[$index]}"
  source_tag="wlw/$component:$version-sif-source-$short_commit"
  archive="$build_temp/$component.tar"
  filename="wlw-$component"_"$version.sif"
  partial="$filename.partial"
  destination="$output_dir/$filename"

  if [[ -e "$destination" && "$overwrite" != "1" ]]; then
    echo "Refusing to overwrite $destination; set WLW_SIF_OVERWRITE=1" >&2
    exit 2
  fi
  docker image inspect "$source_tag" >/dev/null
  docker save --output "$archive" "$source_tag"

  docker run --rm --privileged \
    --entrypoint /bin/sh \
    --volume "$build_temp:/input:ro" \
    --volume "$output_dir:/output" \
    "$builder_image" \
    -ceu "/usr/bin/apptainer build --force '/output/$partial' 'docker-archive:/input/$component.tar'; chown '$(id -u):$(id -g)' '/output/$partial'"

  mv -f -- "$output_dir/$partial" "$destination"
  docker_image_id="$(docker image inspect "$source_tag" --format '{{.Id}}')"
  printf '%s\t%s\t%s\t%s\t%s\n' \
    "$component" "$version" "$commit" "$docker_image_id" "$filename" \
    >> "$output_dir/BUILD_MANIFEST.tsv"
  rm -f -- "$archive"
done

(
  cd "$output_dir"
  sha256sum wlw-person-*.sif > SHA256SUMS
)

echo "SIF build complete: $output_dir"
ls -lh "$output_dir"/*.sif "$output_dir/SHA256SUMS" "$output_dir/BUILD_MANIFEST.tsv"
