import json
import os


def compute_fid(ref_dir, samples_dir, output_path, batch_size=50, device="cuda"):
    """Compute FID between reference and generated images, save as JSON.

    Returns the FID score (float).
    """
    try:
        from pytorch_fid.fid_score import calculate_fid_given_paths
    except ImportError:
        raise ImportError(
            "pytorch-fid not installed. Install with:  pip install pytorch-fid"
        )

    print(f"Computing FID:")
    print(f"  Reference: {ref_dir}")
    print(f"  Samples:   {samples_dir}")

    fid = calculate_fid_given_paths(
        [ref_dir, samples_dir],
        batch_size=batch_size,
        device=device,
        dims=2048,
    )

    result = {"fid": float(fid)}
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"FID: {fid:.4f}")
    print(f"Saved: {output_path}")
    return fid
