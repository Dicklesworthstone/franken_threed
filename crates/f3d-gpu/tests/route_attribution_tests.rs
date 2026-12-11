//! Unit & adversarial tests for `f3d_gpu::route_attribution` (`F3D-07.6`):
//! - Per-route counters increment independently (`new_backend`, `exact_backend`, `retained`)
//! - `ForcedNewBackend` lane refuses retained renderer submissions immediately with call stack
//! - `expectRoute('new-backend')` passes on zero retained draws and fails on retained leak or zero draws
//! - `expectNativeGL` accepts authentic WebGL2 contexts and rejects fabricated/proxy handles

use f3d_gpu::{
    ExecutionLane, NativeGlContextProof, RouteAttributionTracker, SubmissionAttribution,
    SubmissionRoute, expect_native_gl,
};

#[test]
fn t07_6_forced_new_backend_accepts_new_gpu_and_refuses_retained_with_stack() {
    let mut tracker = RouteAttributionTracker::new(ExecutionLane::ForcedNewBackend, 16);

    // Zero submissions must fail expectRoute('new-backend'):
    assert!(tracker.expect_route_new_backend("h1:frame0").is_err());

    // New backend submission succeeds:
    tracker
        .record_submission(SubmissionAttribution {
            frame_index: 1,
            route: SubmissionRoute::NewBackend,
            logical_context: "h1:toon_pass".into(),
            call_stack: "at f3dSubmitPass (f3d_gpu_bridge.js:88:12)".into(),
            declared_exact_gl_contract: false,
        })
        .expect("new backend allowed in forced lane");

    let counts = tracker
        .expect_route_new_backend("h1:toon_pass")
        .expect("expectRoute('new-backend') passes with zero retained draws");
    assert_eq!(counts.new_backend, 1);
    assert_eq!(counts.retained, 0);
    assert_eq!(tracker.observed_owner_route(), "specialized_webgpu");

    // Deliberate retained renderer draw MUST fail immediately with offending call stack:
    let err = tracker
        .record_submission(SubmissionAttribution {
            frame_index: 2,
            route: SubmissionRoute::RetainedRenderer,
            logical_context: "h1:accidental_fallback".into(),
            call_stack: "at WebGLRenderer.render (three.module.js:29412:9)".into(),
            declared_exact_gl_contract: false,
        })
        .expect_err("retained submission MUST fail in forced-new-backend lane");
    assert_eq!(err.offending_route, SubmissionRoute::RetainedRenderer);
    assert!(err.call_stack.contains("WebGLRenderer.render"));

    // Subsequent expectRoute('new-backend') MUST ALSO fail with the same offending stack:
    let post = tracker
        .expect_route_new_backend("h1:toon_pass")
        .expect_err("expectRoute must stay failed after retained leak");
    assert!(post.call_stack.contains("WebGLRenderer.render"));
    assert_eq!(tracker.observed_owner_route(), "retained_js");
}

#[test]
fn t07_6_functional_lane_counts_retained_honestly_and_expect_native_gl_rejects_fakes() {
    // Lane 1 (functional) allows retained submission to execute, but expectRoute('new-backend')
    // still accurately refuses to claim new-backend ownership!
    let mut func = RouteAttributionTracker::new(ExecutionLane::Functional, 8);
    func.record_submission(SubmissionAttribution {
        frame_index: 0,
        route: SubmissionRoute::NewBackend,
        logical_context: "h2:main".into(),
        call_stack: "at f3dSubmit (bridge.js:42)".into(),
        declared_exact_gl_contract: false,
    })
    .unwrap();
    func.record_submission(SubmissionAttribution {
        frame_index: 0,
        route: SubmissionRoute::RetainedRenderer,
        logical_context: "h2:overlay".into(),
        call_stack: "at gl.drawElements (three.module.js:21100)".into(),
        declared_exact_gl_contract: false,
    })
    .unwrap();
    assert_eq!(func.counts().new_backend, 1);
    assert_eq!(func.counts().retained, 1);
    let err = func.expect_route_new_backend("h2:main").unwrap_err();
    assert!(err.call_stack.contains("gl.drawElements"));

    // Exact lane MUST refuse NewBackend submissions AND expectRoute('new-backend') MUST fail in Exact lane:
    let mut exact = RouteAttributionTracker::new(ExecutionLane::Exact, 8);
    exact
        .record_submission(SubmissionAttribution {
            frame_index: 0,
            route: SubmissionRoute::ExactBackend,
            logical_context: "h1:exact_webgl".into(),
            call_stack: "at WebGLRenderer.render".into(),
            declared_exact_gl_contract: true,
        })
        .unwrap();
    assert!(exact.expect_route_new_backend("h1:exact_webgl").is_err());
    assert!(
        exact
            .record_submission(SubmissionAttribution {
                frame_index: 1,
                route: SubmissionRoute::NewBackend,
                logical_context: "h1:wrong_route_in_exact".into(),
                call_stack: "at f3dSubmit".into(),
                declared_exact_gl_contract: false,
            })
            .is_err()
    );

    // Lane 3 (exact) + expectNativeGL:
    let authentic = NativeGlContextProof {
        logical_context: "h1:exact_webgl".into(),
        context_constructor_name: "WebGL2RenderingContext".into(),
        authentic_host_instance: true,
        version_string: "WebGL 2.0 (OpenGL ES 3.0 Chromium)".into(),
        is_fabricated_handle: false,
    };
    assert!(expect_native_gl(&authentic).is_ok());

    let mut fake = authentic.clone();
    fake.is_fabricated_handle = true;
    assert!(expect_native_gl(&fake).is_err());

    let mut stub_obj = authentic;
    stub_obj.authentic_host_instance = false;
    stub_obj.context_constructor_name = "FakeGlShim".into();
    assert!(expect_native_gl(&stub_obj).is_err());
}
