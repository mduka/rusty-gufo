//! Runner validation (`ValidateRunner`).

use super::*;

pub(super) fn validate_runner<R: TextModelRunner>(
    runner: Arc<R>,
    state_count: usize,
) -> Result<Validated<R>> {
    if state_count == 0 {
        return Err(Error::invalid(
            "text runner state count must be at least one",
        ));
    }
    let descriptor = runner.descriptor();
    if descriptor.model_id.is_empty() {
        return Err(Error::invalid("text runner model ID must not be empty"));
    }
    if descriptor.state_abi.is_empty() {
        return Err(Error::invalid("text runner state ABI must not be empty"));
    }
    if descriptor.max_context == 0 {
        return Err(Error::invalid(
            "text runner maximum context must be at least one token",
        ));
    }

    let resources = runner.resource_claim();
    // More sessions than fit at full context may share their demand-mapped
    // state (Gufo #715, `FitSessions`); otherwise they are refused.
    let mut shared_state = None;
    if let (Some(capacity), Some(per_request)) = (
        resources.state_capacity_bytes,
        per_state_reservation_bytes(&resources)?,
    ) {
        let fit = gufo_mem::fit_sessions(
            state_count,
            per_request,
            resources.demand_mapped_state_bytes.unwrap_or(0),
            capacity,
        );
        match fit.kind {
            gufo_mem::FitKind::Fits => {}
            gufo_mem::FitKind::Shared => shared_state = Some(fit),
            gufo_mem::FitKind::Refused => {
                let describe = |bytes: usize| {
                    format!(
                        "{bytes} bytes ({:.1} GiB)",
                        bytes as f64 / (1u64 << 30) as f64
                    )
                };
                let fitting = fit.full_sessions;
                let advice = match fitting {
                    0 => "no session fits at this context, reduce --context".to_owned(),
                    1 => "at most 1 session fits at this context, reduce --sessions or --context"
                        .to_owned(),
                    _ => format!(
                        "at most {fitting} sessions fit at this context, reduce --sessions or \
                         --context"
                    ),
                };
                return Err(Error::invalid(format!(
                    "text runner request-state claim exceeds state capacity: {state_count} \
                     sessions at {}-token context need {} each, but only {} of device memory is \
                     available; {advice}",
                    descriptor.max_context,
                    describe(per_request),
                    describe(capacity),
                )));
            }
        }
    }

    let plans = runner.supported_plans();
    if plans.is_empty() {
        return Err(Error::invalid(
            "text runner must expose at least one execution plan",
        ));
    }
    for (index, plan) in plans.iter().enumerate() {
        if plan.physical_width == 0 {
            return Err(Error::invalid(
                "text runner execution plan width must be at least one",
            ));
        }
        let consistent = match plan.kind {
            TextExecutionPlanKind::Serial => plan.physical_width == 1,
            TextExecutionPlanKind::Batched => plan.physical_width >= 2,
        };
        if !consistent {
            return Err(Error::invalid(
                "text runner execution plan kind and width are inconsistent",
            ));
        }
        if plans[..index].contains(plan) {
            return Err(Error::invalid("text runner execution plans must be unique"));
        }
    }
    if !plans.contains(&TextExecutionPlan::SERIAL) {
        return Err(Error::invalid(
            "text runner must support the serial single-request plan",
        ));
    }
    Ok(Validated {
        runner,
        descriptor,
        plans,
        shared_state,
    })
}
