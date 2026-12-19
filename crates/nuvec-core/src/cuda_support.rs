//! Admission for the subset qualified by a particular release.
use crate::{Array, CudaProfile, DeviceReport, default_stream};

/// A current CUDA admission decision. Recheck at submission with
/// [`crate::Scheduled::eval_qualified_cuda`]. A report cannot authorize execution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaSupport {
    /// `outside_profile`, `unavailable`, `unknown` or `qualified`.
    pub status: &'static str,
    /// Stable reason for this decision.
    pub code: &'static str,
    /// Blocking primitive, `graph` or `host`.
    pub operation: &'static str,
    /// Suggested next step. Do not parse this text.
    pub remedy: &'static str,
}

fn host(status: &'static str, code: &'static str, remedy: &'static str) -> CudaSupport {
    CudaSupport {
        status,
        code,
        operation: "host",
        remedy,
    }
}

// Keep the runtime allowlist aligned with the release hardware checks.
// Driver API levels are independent of installed NVIDIA release strings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Identity<'a> {
    model: &'a str,
    capability: (u32, u32),
    driver_api: u32,
    driver_release: &'a str,
}
const APPROVED: &[Identity<'static>] = &[
    Identity {
        model: "NVIDIA A40",
        capability: (8, 6),
        driver_api: 13020,
        driver_release: "595.112.07",
    },
    Identity {
        model: "NVIDIA L4",
        capability: (8, 9),
        driver_api: 13020,
        driver_release: "595.112.07",
    },
];

fn qualify(rows: &[Identity<'_>], identity: Option<Identity<'_>>, overrides: bool) -> CudaSupport {
    if overrides {
        return host(
            "outside_profile",
            "math_override",
            "Restart without CUDA math or tile overrides.",
        );
    }
    if rows.is_empty() {
        return host(
            "unknown",
            "unqualified_build",
            "Use a qualified CUDA build or explicitly select another backend.",
        );
    }
    let Some(actual) = identity
        .filter(|v| !v.driver_release.is_empty() && !v.model.is_empty() && v.driver_api != 0)
    else {
        return host(
            "unknown",
            "missing_identity",
            "Verify the installed NVIDIA driver release and GPU identity.",
        );
    };
    if !rows.contains(&actual) {
        return host(
            "outside_profile",
            "untested_host",
            "Use an exact tested GPU and driver combination.",
        );
    }
    host("qualified", "ok", "Recheck at submission.")
}

fn overrides() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        use nuvec_gpu::cuda::tile::F32Mode;
        if F32Mode::reduced_precision_selected() {
            return true;
        }
    }
    ["NUVEC_CUDA_TF32", "NUVEC_CUDA_GEMM_TILES"]
        .iter()
        .any(|name| std::env::var_os(name).is_some())
}

pub(crate) fn check(graph: CudaProfile, arrays: &[Array]) -> CudaSupport {
    if graph.status != "candidate" {
        return CudaSupport {
            status: "outside_profile",
            code: graph.code,
            operation: graph.operation,
            remedy: graph.remedy,
        };
    }
    let report = DeviceReport::cuda();
    if let Some(action) = report.action() {
        return host("unavailable", report.status.code(), action);
    }
    let stream = default_stream();
    if !report.selected
        || stream.index != 0
        || stream.device.index != 0
        || arrays.iter().any(|a| a.stream() != stream)
    {
        return host(
            "outside_profile",
            "cuda_placement",
            "Build and submit the graph inside the same CUDA device zero scope on stream zero.",
        );
    }
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return host("outside_profile", "platform", "Use Linux x86-64.");
    }
    let changed_math = overrides();
    if APPROVED.is_empty() || changed_math {
        return qualify(APPROVED, None, changed_math);
    }
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let release = nuvec_gpu::cuda::driver_release();
        let actual =
            crate::cuda::runtime()
                .ok()
                .zip(release.as_deref())
                .map(|(runtime, driver_release)| {
                    let info = runtime.info();
                    Identity {
                        model: &info.name,
                        capability: info.compute_capability,
                        driver_api: info.driver_version,
                        driver_release,
                    }
                });
        qualify(APPROVED, actual, false)
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    qualify(APPROVED, None, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_release_only() {
        let a = Identity {
            model: "NVIDIA A40",
            capability: (8, 6),
            driver_api: 13020,
            driver_release: "595.112.07",
        };
        assert_eq!(qualify(&[], Some(a), false).code, "unqualified_build");
        assert_eq!(qualify(APPROVED, Some(a), false).status, "qualified");
        assert_eq!(
            qualify(
                APPROVED,
                Some(Identity {
                    model: "NVIDIA L4",
                    capability: (8, 9),
                    ..a
                }),
                false
            )
            .status,
            "qualified"
        );
        let decide = |h| qualify(&[a], h, false);
        assert_eq!(decide(None).code, "missing_identity");
        assert_eq!(
            decide(Some(Identity {
                driver_release: "",
                ..a
            }))
            .code,
            "missing_identity"
        );
        assert_eq!(qualify(&[a], Some(a), true).code, "math_override");
        for different in [
            Identity {
                driver_api: 13030,
                driver_release: "595.112.08",
                ..a
            },
            Identity {
                driver_release: "595.112.08",
                ..a
            },
            Identity {
                driver_api: 13030,
                ..a
            },
            Identity {
                driver_release: "13020",
                ..a
            },
            Identity {
                model: "NVIDIA L4",
                ..a
            },
            Identity {
                capability: (8, 9),
                ..a
            },
        ] {
            assert_eq!(decide(Some(different)).code, "untested_host");
        }
        assert_eq!(decide(Some(a)).status, "qualified");
    }
}
