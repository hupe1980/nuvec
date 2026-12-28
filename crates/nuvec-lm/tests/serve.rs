//! A `Batch` answers as its `LocalModel` does, from threads and async tasks, frees sessions when
//! answers are dropped, and never leaves a caller waiting.

#[path = "common/checkpoint.rs"]
mod checkpoint;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Wake, Waker};

use checkpoint::Fixture;
use nuvec::{Device, Error, with_stream};
use nuvec_lm::{
    Batch, BatcherOptions, FinishReason, GenerateOptions, LocalModel, Session, TextGeneration,
};

fn open(name: &str) -> (Fixture, Arc<LocalModel>) {
    let dir = Fixture::new(name);
    let template = "{% for m in messages %}{{ m.content }}{% endfor %}";
    std::fs::write(dir.0.join("chat_template.jinja"), template).unwrap();
    let model = with_stream(Device::cpu(), || LocalModel::open(dir.path()).unwrap());
    (dir, Arc::new(model))
}

fn batch(model: &Arc<LocalModel>, options: BatcherOptions) -> Batch {
    with_stream(Device::cpu(), || {
        Batch::new(model.clone(), options).unwrap()
    })
}

fn tokens(n: usize) -> GenerateOptions {
    GenerateOptions {
        max_tokens: n,
        ignore_eos: true,
        row_exact: true,
        ..Default::default()
    }
}

/// Runs a future-like poll to its end, parking in between; how often it had to.
#[derive(Default)]
struct Parked(Mutex<bool>, Condvar);

impl Wake for Parked {
    fn wake(self: Arc<Self>) {
        *self.0.lock().unwrap() = true;
        self.1.notify_one();
    }
}

fn block_on<T>(mut poll: impl FnMut(&mut Context<'_>) -> Poll<T>) -> (T, usize) {
    let parked = Arc::new(Parked::default());
    let waker = Waker::from(parked.clone());
    for waits in 0.. {
        if let Poll::Ready(value) = poll(&mut Context::from_waker(&waker)) {
            return (value, waits);
        }
        let mut woken = parked.0.lock().unwrap();
        while !*woken {
            woken = parked.1.wait(woken).unwrap();
        }
        *woken = false;
    }
    unreachable!()
}

#[test]
fn threads_get_the_answers_of_the_model() {
    let (_dir, model) = open("serve-threads");
    let batch = batch(&model, BatcherOptions::default());
    let prompts: Vec<Vec<u32>> = (1..7).map(|i| (i..i * 5 + 3).collect()).collect();
    let alone: Vec<Vec<u32>> = with_stream(Device::cpu(), || {
        let run = |p: &Vec<u32>| {
            let mut answer = model.stream_ids(p, tokens(9)).unwrap();
            answer.by_ref().for_each(|part| drop(part.unwrap()));
            answer.token_ids().to_vec()
        };
        prompts.iter().map(run).collect()
    });
    std::thread::scope(|threads| {
        for (prompt, alone) in prompts.iter().zip(&alone) {
            let batch = batch.clone();
            threads.spawn(move || {
                let mut answer = batch.stream_ids(prompt, tokens(9)).unwrap();
                answer.by_ref().for_each(|part| drop(part.unwrap()));
                assert_eq!(answer.token_ids(), alone);
                assert_eq!(answer.finish_reason(), Some(&FinishReason::Length));
                assert!(answer.next().is_none());
            });
        }
    });
    let stats = batch.stats();
    assert_eq!((stats.waiting, stats.reading, stats.running), (0, 0, 0));
    assert_eq!(stats.generated_tokens, 9 * prompts.len());

    // Text and chat, collected.
    let one = with_stream(Device::cpu(), || {
        model.generate_text("ab", tokens(5)).unwrap()
    });
    let two = batch.generate_text("ab", tokens(5)).unwrap();
    assert_eq!((one.text, one.prompt_tokens), (two.text, two.prompt_tokens));
    let messages = [nuvec_lm::chat::message("user", "abba")];
    let one = with_stream(Device::cpu(), || {
        model
            .chat(&messages, Default::default(), tokens(5))
            .unwrap()
    });
    let two = batch
        .chat(&messages, Default::default(), tokens(5))
        .unwrap();
    assert_eq!(
        one.output.message().to_string(),
        two.output.message().to_string()
    );
    assert_eq!((one.prompt_tokens, two.generated_tokens), (4, 5));
}

#[test]
fn tasks_are_woken() {
    let (_dir, model) = open("serve-tasks");
    let batch = batch(&model, BatcherOptions::default());
    // "a" is followed by "b", which has text.
    let mut answer = batch.stream_text("a", tokens(1)).unwrap();
    let (first, _) = block_on(|cx| answer.poll_next(cx));
    assert_eq!(first.unwrap().unwrap(), "b");
    assert!(block_on(|cx| answer.poll_next(cx)).0.is_none());

    let mut answer = batch.stream_ids(&[1, 2, 3], tokens(64)).unwrap();
    let (mut waited, mut ended) = (0, false);
    while !ended {
        let (part, waits) = block_on(|cx| answer.poll_next(cx));
        (waited, ended) = (waited + waits, part.is_none());
    }
    assert!(waited > 0);
    assert_eq!(answer.generated_tokens(), 64);
}

#[test]
fn dropping_an_answer_frees_its_session() {
    let (_dir, model) = open("serve-drop");
    let batch = batch(&model, BatcherOptions::default());
    let session = Session::new();
    let with = |n| GenerateOptions {
        session: Some(session.clone()),
        ..tokens(n)
    };
    let mut answer = batch.stream_ids(&[1, 2, 3, 4], with(200)).unwrap();
    let _ = block_on(|cx| match answer.poll_next(cx) {
        Poll::Pending if answer.generated_tokens() < 3 => Poll::Pending,
        _ => Poll::Ready(()),
    });
    assert!(batch.stream_ids(&[1], with(1)).is_err(), "busy");
    drop(answer);
    let read = session.context().unwrap().unwrap().len();
    assert!(read >= 4, "{read}");
    let answer = batch.generate_text("a", with(2)).unwrap();
    assert_eq!(answer.generated_tokens, 2);

    // Answers outlive the handle.
    let mut answer = batch.stream_ids(&[1, 2], tokens(20)).unwrap();
    drop(batch);
    answer.by_ref().for_each(|part| drop(part.unwrap()));
    assert_eq!(answer.generated_tokens(), 20);
}

#[test]
fn wrong_and_too_many_requests_fail_at_the_call() {
    let (_dir, model) = open("serve-busy");
    let options = BatcherOptions {
        max_batch: 1,
        max_waiting: 1,
        ..Default::default()
    };
    let batch = batch(&model, options);
    assert!(batch.stream_ids(&[], tokens(1)).is_err());
    assert!(batch.stream_ids(&[1 << 30], tokens(1)).is_err());
    let answers: Vec<_> = (0..8)
        .map(|_| batch.stream_ids(&[1, 2], tokens(100)))
        .collect();
    let refused = answers
        .iter()
        .filter(|a| matches!(a, Err(Error::Busy(_))))
        .count();
    assert!((5..=7).contains(&refused), "{refused}");
    for answer in answers.into_iter().flatten() {
        let mut answer = answer;
        answer.by_ref().for_each(|part| drop(part.unwrap()));
        assert_eq!(answer.generated_tokens(), 100);
    }
    let invalid = BatcherOptions {
        max_batch: 0,
        ..Default::default()
    };
    assert!(Batch::new(model, invalid).is_err());
}

/// A waker that drops the answer, with the last handle, on the batch's own thread.
#[test]
fn an_answer_can_end_on_the_batch_s_thread() {
    struct Dropping(Mutex<Option<TextGeneration<'static>>>, Condvar);
    impl Wake for Dropping {
        fn wake(self: Arc<Self>) {
            let answer = self.0.lock().unwrap().take();
            drop(answer);
            self.1.notify_one();
        }
    }
    let (_dir, model) = open("serve-waker");
    let batch = batch(&model, BatcherOptions::default());
    let session = Session::new();
    let options = GenerateOptions {
        session: Some(session.clone()),
        ..tokens(500)
    };
    let mut answer = batch.stream_ids(&[1, 2, 3], options).unwrap();
    drop(batch);
    let slot = Arc::new(Dropping(Mutex::new(None), Condvar::new()));
    let waker = Waker::from(slot.clone());
    let mut held = slot.0.lock().unwrap();
    while answer
        .poll_next(&mut Context::from_waker(&waker))
        .is_ready()
    {}
    *held = Some(answer);
    while held.is_some() {
        held = slot.1.wait(held).unwrap();
    }
    drop(held);
    while session.context().is_err() {
        std::thread::yield_now();
    }
}
