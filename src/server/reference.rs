//! Test-only bridge for bench/eval_guard_reference.py. Keep the real scanner's
//! input sanitation, chunk boundaries and candidate ordering in reference runs.
use super::*;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

#[derive(Deserialize)]
struct Case {
    id: String,
    request: GuardScanRequest,
}

pub(super) fn export(
    pb: &PromptBuilder,
    mut questions: BuiltinQuestions,
    dir: &Path,
) -> anyhow::Result<()> {
    let override_path = dir.join("question.json");
    let custom = if override_path.exists() {
        let spec: QuestionSpec = serde_json::from_reader(File::open(override_path)?)?;
        anyhow::ensure!(
            matches!(spec.kind, QuestionKind::Noul),
            "expected a binary question"
        );
        questions.user = pb.encode_question(&spec, None)?;
        Some(spec)
    } else {
        None
    };
    let cases = BufReader::new(File::open(dir.join("requests.jsonl"))?);
    let mut output = BufWriter::new(
        File::options()
            .write(true)
            .create_new(true)
            .open(dir.join("inputs.jsonl"))?,
    );
    for line in cases.lines() {
        let Case { id, request } = serde_json::from_str(&line?)?;
        let question = match (&custom, &request.mode) {
            (Some(spec), ScanMode::UserPrompt) => spec.clone(),
            (Some(_), _) => anyhow::bail!("only user_prompt accepts a study question"),
            (None, mode) => build_guard_noul_question(mode),
        };
        let (source, mode, chunks) = prepare_scan_chunks(pb, &questions, &request, 4096)
            .map_err(|_| anyhow::anyhow!("could not prepare scan {id}"))?;
        let mut segments = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let prompt = pb.assemble(&chunk.state, questions.scan(&request.mode));
            let ids: Vec<_> = prompt.candidates.iter().map(|c| c.token_id).collect();
            let state = json!({"source_url": source, "content_type": mode, "untrusted_content": chunk.text});
            segments
                .push(json!({"state": state, "tokens": prompt.token_ids, "candidate_ids": ids}));
        }
        let entry = json!({"id": id, "question": question, "segments": segments});
        serde_json::to_writer(&mut output, &entry)?;
        writeln!(output)?;
    }
    output.flush()?;
    Ok(())
}
