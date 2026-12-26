// Copyright (c) 2026 Janat Yasser. All rights reserved.
/*
 * Draws the pictures of the README (docs/pictures/*.svg), each for wide screens and for phones.
 *
 *     cd docs/draw && npm install && node draw.mjs
 *
 * The ticks and crosses of the second picture are read from outputs/challenge_b_metrics.json, in the order of the test.
 * The three marked sentences of the first are what the app itself says about that answer (docs/factcheck.gif).
 */
import fs from 'fs';
import { Picture, font, g, rect, path, line, width, random, n } from './kit.mjs';

font('h', 'source-serif-4', 900);
font('s', 'source-serif-4', 400);
font('i', 'source-serif-4', 400, 'italic');
font('b', 'public-sans', 700);
font('t', 'public-sans', 400);
font('p', 'covered-by-your-grace', 400);

const { metrics, rows } = JSON.parse(
  fs.readFileSync(new URL('../../outputs/challenge_b_metrics.json', import.meta.url), 'utf8'),
);
const RED = '#e2231a',
  PEN = '#d92018',
  GREEN = '#137a43',
  BLUE = '#1f55c4',
  INK = '#17151a',
  PAPER = '#fdfdfe',
  GREY = '#5d5a63';

/** A stroke that looks drawn: a slightly bowed line from a to b. */
const stroke = (x1, y1, x2, y2, bow = 3) =>
  `M${n(x1)} ${n(y1)}Q${n((x1 + x2) / 2)} ${n((y1 + y2) / 2 - bow)} ${n(x2)} ${n(y2)}`;
const wave = (x1, x2, y, len = 9, amp = 3) => {
  const k = Math.max(2, Math.round((x2 - x1) / len)),
    s = (x2 - x1) / k;
  let d = `M${n(x1)} ${n(y)}`;
  for (let i = 0; i < k; i++) d += `q${n(s / 2)} ${n(i % 2 ? 2 * amp : -2 * amp)} ${n(s)} 0`;
  return d;
};

// ---------- says who? ----------

/** The marks appear one after another; each loop starts and ends on the finished page. */
const marks = (list) =>
  list
    .map(
      ([name, from, to]) =>
        `.${name}{stroke-dasharray:1;animation:${name} 14s ease-in-out infinite}@keyframes ${name}{0%,42%{stroke-dashoffset:0;opacity:1}44%{stroke-dashoffset:0;opacity:0}44.1%,${from - 0.1}%{stroke-dashoffset:1;opacity:0}${from}%{stroke-dashoffset:1;opacity:1}${to}%,100%{stroke-dashoffset:0;opacity:1}}.${name}w{animation:${name}w 14s ease-out infinite}@keyframes ${name}w{0%,42%{opacity:1;clip-path:inset(-30% -5% -30% -5%)}44%{opacity:0;clip-path:inset(-30% -5% -30% -5%)}44.1%,${to}%{opacity:0;clip-path:inset(-30% 100% -30% -5%)}${to + 0.1}%{opacity:1;clip-path:inset(-30% 100% -30% -5%)}${to + 5}%,100%{opacity:1;clip-path:inset(-30% -5% -30% -5%)}}`,
    )
    .join('');

function hero(phone) {
  const [w, h] = phone ? [640, 1010] : [880, 500];
  const p = new Picture(phone ? 'hero-phone' : 'hero', w, h, {
    bg: RED,
    radius: phone ? 34 : 26,
    title:
      'Says who? A fact checker for AI answers. A long strip of printed text, marked with a pen. The speed of light in a vacuum is 150,000 kilometers per second: the number is struck out in red and 299,792 written above it. It has defined the meter since 1983: underlined in green, a source backs it. Light is the fastest thing in the universe: a wavy blue line, no source says so.',
  });
  const size = phone ? 38 : 27,
    lead = phone ? 78 : 56,
    x0 = phone ? 74 : 52,
    sw = phone ? 640 : 470;
  const text = phone
    ? [
        'The speed of light in',
        'a vacuum is 150,000',
        'kilometers per second.',
        'It has defined the',
        'meter since 1983.',
        'Light is the fastest',
        'thing in the universe.',
      ]
    : [
        'The speed of light in a vacuum',
        'is 150,000 kilometers per',
        'second. It has defined the',
        'meter since 1983. Light is the',
        'fastest thing in the universe.',
      ];
  const y = (i) => i * lead,
    at = (i, s) => {
      const k = text[i].indexOf(s);
      return [x0 + width(text[i].slice(0, k), size, 's'), x0 + width(text[i].slice(0, k + s.length), size, 's')];
    };
  const sheet = [rect(0, -400, sw, 1700, PAPER)],
    pen = phone ? 4.6 : 3.4,
    u = size * 0.24;
  text.forEach((s, i) => sheet.push(p.text(s, x0, y(i), size, 's', INK)));
  const under = (i, s, cls, c, f) => {
    const [a, b] = at(i, s);
    return line(f(a, b, y(i) + u), c, pen, { class: cls, pathLength: 1 });
  };
  const [na, nb] = at(1, '150,000');
  sheet.push(
    line(stroke(na - 5, y(1) - size * 0.26, nb + 6, y(1) - size * 0.32, 3), PEN, pen + 0.8, {
      class: 'one',
      pathLength: 1,
    }),
  );
  sheet.push(
    p.text('299,792', (na + nb) / 2, y(1) - size * 0.86, size * 1.32, 'p', PEN, { anchor: 'middle', class: 'onew' }),
  );
  const flat = (a, b, yy) => stroke(a, yy, b, yy - 1, -2),
    wavy = (a, b, yy) => wave(a, b, yy, phone ? 13 : 9.5, phone ? 3.6 : 2.7);
  if (phone)
    sheet.push(
      under(3, 'It has defined the', 'two', GREEN, flat),
      under(4, 'meter since 1983.', 'two', GREEN, flat),
      under(5, 'Light is the fastest', 'three', BLUE, wavy),
      under(6, 'thing in the universe.', 'three', BLUE, wavy),
    );
  else
    sheet.push(
      under(2, 'It has defined the', 'two', GREEN, flat),
      under(3, 'meter since 1983.', 'two', GREEN, flat),
      under(3, 'Light is the', 'three', BLUE, wavy),
      under(4, 'fastest thing in the universe.', 'three', BLUE, wavy),
    );
  // a tick and two notes in the margin
  const tick = (x, yy, s) =>
    line(
      `M${n(x)} ${n(yy - s * 0.35)}Q${n(x + s * 0.18)} ${n(yy - s * 0.15)} ${n(x + s * 0.3)} ${n(yy)}Q${n(x + s * 0.5)} ${n(yy - s * 0.75)} ${n(x + s)} ${n(yy - s * 1.1)}`,
      GREEN,
      pen + 1,
      { class: 'two', pathLength: 1 },
    );
  if (phone)
    sheet.push(
      tick(at(4, 'meter since 1983.')[1] + 26, y(4), 34),
      p.text('no source says so', x0 + 4, y(6) + 66, 47, 'p', BLUE, { class: 'threew' }),
    );
  else
    sheet.push(
      tick(-0 + x0 - 36, y(3) - 2, 22),
      p.text('no source says so', at(4, 'fastest thing in the universe.')[1] - 4, y(4) + 45, 33, 'p', BLUE, {
        anchor: 'end',
        class: 'threew',
      }),
    );
  p.css = marks([
    ['one', 48, 52],
    ['two', 62, 67],
    ['three', 76, 82],
  ]);
  p.extra = `<filter id="lift" x="-10%" y="-5%" width="120%" height="110%"><feDropShadow dx="0" dy="6" stdDeviation="11" flood-color="#5a0703" flood-opacity=".45"/></filter>`;
  const body = [
    g(sheet, {
      transform: phone ? 'translate(34 432) rotate(-2.4)' : 'translate(394 134) rotate(2.6)',
      filter: 'url(#lift)',
    }),
  ];
  if (phone)
    body.push(
      rect(0, 0, 640, 322, RED),
      p.text('Says who?', 38, 172, 134, 'h', '#fff', { ls: -0.035 }),
      p.text('RAG Faithfulness Detector', 42, 58, 25, 'b', '#fff'),
      p.lines(
        ['A fact checker for AI answers.', 'It marks every claim and shows its source.'],
        42,
        232,
        27,
        't',
        '#fff',
        38,
      ),
    );
  else
    body.push(
      p.text('RAG Faithfulness Detector', 41, 58, 17, 'b', '#fff'),
      p.lines(['Says', 'who?'], 34, 214, 146, 'h', '#fff', 146, { ls: -0.04 }),
      p.lines(
        ['A fact checker for AI answers.', 'It marks every claim', 'and shows its source.'],
        41,
        414,
        19,
        't',
        '#fff',
        26,
      ),
    );
  p.save(body);
}

// ---------- the hard test ----------

function test(phone) {
  const good = rows.filter((r) => r.correct).length,
    [w, h] = phone ? [640, 1270] : [880, 590];
  const kinds = [
    ['paraphrase', 'Same fact, new words', 'Should be accepted'],
    ['entity_swap', 'One name swapped', 'Should be caught'],
  ].map((k) => [...k, rows.filter((r) => r.kind === k[0])]);
  const score = kinds.map(([, , , list]) => list.filter((r) => r.correct).length);
  const p = new Picture(phone ? 'test-phone' : 'test', w, h, {
    bg: PAPER,
    radius: phone ? 34 : 26,
    title: `The hard test. Fifty sentences the checker had never seen, marked like an exam. Same fact in new words: ${score[0]} of 25 accepted. One name swapped: ${score[1]} of 25 caught. Together ${good} of 50, circled in red. The first version got 23. On the easy test, where true sentences are copied word for word, the first version had scored 100 percent.`,
  });
  const rand = random(7),
    m = phone ? 42 : 40;
  const body = [
    rect(0.75, 0.75, w - 1.5, h - 1.5, 'none', { rx: phone ? 33 : 25, stroke: '#dcdae2', strokeWidth: 1.5 }),
  ]; // an edge on white pages
  body.push(p.text('The hard test.', m - 2, phone ? 118 : 96, phone ? 88 : 76, 'h', INK, { ls: -0.03 }));
  body.push(
    phone
      ? p.lines(['Fifty sentences the checker', 'had never seen.'], m, 166, 28, 't', GREY, 37)
      : p.text('Fifty sentences the checker had never seen.', m + 2, 132, 19, 't', GREY),
  );
  // the grade, corrected by hand
  const gx = phone ? 420 : 748,
    gy = phone ? 1150 : 104,
    gs = phone ? 128 : 92;
  const half = width(`${good}/50`, gs, 'p') / 2;
  body.push(p.text(`${good}/50`, gx, gy, gs, 'p', PEN, { anchor: 'middle' }));
  const rx = half + gs * 0.3,
    ry = gs * 0.62,
    cy = gy - gs * 0.31;
  body.push(
    line(
      `M${n(gx - rx * 0.55)} ${n(cy - ry * 0.86)}C${n(gx + rx * 0.4)} ${n(cy - ry * 1.32)} ${n(gx + rx * 1.12)} ${n(cy - ry * 0.75)} ${n(gx + rx)} ${n(cy + ry * 0.1)}C${n(gx + rx * 0.85)} ${n(cy + ry * 1.2)} ${n(gx - rx * 0.75)} ${n(cy + ry * 1.28)} ${n(gx - rx)} ${n(cy + ry * 0.2)}C${n(gx - rx * 1.12)} ${n(cy - ry * 0.75)} ${n(gx - rx * 0.2)} ${n(cy - ry * 1.16)} ${n(gx + rx * 0.42)} ${n(cy - ry * 1.02)}`,
      PEN,
      phone ? 5 : 3.8,
      { class: 'ring', pathLength: 1 },
    ),
  );
  p.css = `.ring{stroke-dasharray:1;animation:ring 13s ease-in-out infinite}@keyframes ring{0%,40%{stroke-dashoffset:0;opacity:1}42%{stroke-dashoffset:0;opacity:0}42.1%,84%{stroke-dashoffset:1;opacity:0}84.1%{stroke-dashoffset:1;opacity:1}91%,100%{stroke-dashoffset:0;opacity:1}}.m{animation:m 13s ease-out infinite}@keyframes m{0%,40%{opacity:1}42%,44%{opacity:0}45%,100%{opacity:1}}`;
  const sample = [
    ['“Since 1983, the metre has been defined using', 'light’s speed in a vacuum, about 299,792 km', 'per second.”'],
    [
      '“The speed of light in water is 299,792',
      'kilometers per second, a physical constant',
      'used to define the meter since 1983.”',
    ],
  ];
  kinds.forEach(([, name, should, list], k) => {
    const x = phone ? m : m + k * 412,
      y = phone ? 262 + k * 380 : 206,
      cw = phone ? 556 : 388,
      fs = phone ? 25 : 18.5,
      lead = phone ? 37 : 28;
    body.push(line(`M${x} ${y - (phone ? 34 : 27)}H${x + cw}`, INK, phone ? 3 : 2.2));
    body.push(
      p.text(name, x, y + (phone ? 8 : 5), phone ? 29 : 21, 'b', INK),
      p.text(should, x + cw, y + (phone ? 8 : 5), phone ? 24 : 16, 't', GREY, { anchor: 'end' }),
    );
    const sy = y + (phone ? 66 : 51);
    sample[k].forEach((s, i) => body.push(p.text(s, x, sy + i * lead, fs, 'i', INK)));
    if (k) {
      const a = x + width('“The speed of light in ', fs, 'i'),
        b = a + width('water', fs, 'i');
      body.push(
        line(stroke(a - 3, sy - fs * 0.24, b + 4, sy - fs * 0.32, 2), PEN, phone ? 4 : 3),
        p.text('a vacuum', (a + b) / 2, sy - fs * 0.86, fs * 1.32, 'p', PEN, { anchor: 'middle' }),
      );
    } else {
      const s = sample[k].at(-1),
        e = x + width(s, fs, 'i') + 14;
      body.push(
        line(
          `M${n(e)} ${n(sy + 2 * lead - fs * 0.35)}q${n(fs * 0.2)} ${n(fs * 0.15)} ${n(fs * 0.3)} ${n(fs * 0.36)}q${n(fs * 0.25)} ${n(-fs * 0.7)} ${n(fs * 0.85)} ${n(-fs * 1.05)}`,
          GREEN,
          phone ? 4.4 : 3.4,
        ),
      );
    }
    // one mark per sentence, in the order of the test
    const cols = 13,
      gap = cw / cols,
      ty = y + (phone ? 200 : 160),
      s = phone ? 25 : 18;
    list.forEach((r, i) => {
      const cx = x + (i % cols) * gap + gap * 0.42 + (rand() - 0.5) * 3,
        cy = ty + Math.floor(i / cols) * (phone ? 50 : 37) + (rand() - 0.5) * 3,
        t = 1 + (k * 25 + i) * 0.082;
      const d = r.correct
        ? `M${n(cx - s * 0.42)} ${n(cy)}Q${n(cx - s * 0.22)} ${n(cy + s * 0.16)} ${n(cx - s * 0.12)} ${n(cy + s * 0.36)}Q${n(cx + s * 0.1)} ${n(cy - s * 0.4)} ${n(cx + s * (0.52 + rand() * 0.12))} ${n(cy - s * (0.62 + rand() * 0.16))}`
        : `M${n(cx - s * 0.4)} ${n(cy - s * 0.42)}L${n(cx + s * 0.42)} ${n(cy + s * 0.4)}M${n(cx + s * 0.44)} ${n(cy - s * 0.44)}L${n(cx - s * 0.42)} ${n(cy + s * 0.42)}`;
      body.push(
        line(d, r.correct ? GREEN : PEN, phone ? 4.4 : 3.3, { class: 'm', style: `animation-delay:${n(0.1 * t)}s` }),
      );
    });
    const ry2 = ty + (phone ? 114 : 84);
    body.push(
      p.text(`${score[k]} of 25`, x, ry2, phone ? 34 : 25, 'h', INK),
      p.text(
        k ? 'caught' : 'accepted',
        x + width(`${score[k]} of 25 `, phone ? 34 : 25, 'h') + 3,
        ry2,
        phone ? 27 : 19,
        't',
        GREY,
      ),
    );
  });
  if (phone) {
    body.push(
      line(`M${m} 992H${640 - m}`, '#d9d7de', 2),
      p.text('23/50', 132, 1128, 74, 'p', '#8b8791', { anchor: 'middle' }),
      line(stroke(58, 1106, 208, 1096, 4), PEN, 5),
      p.text('the first version', m, 1180, 24, 't', GREY),
    );
    body.push(p.text('It had scored 100% on the easy test.', m, 1240, 24, 't', GREY));
  } else {
    body.push(rect(1.5, 500, 877, 88.5, '#f1f0f4', { rx: 24 }), rect(1.5, 500, 877, 40, '#f1f0f4'));
    body.push(
      p.text('23/50', 88, 558, 50, 'p', '#8b8791', { anchor: 'middle' }),
      line(stroke(38, 545, 140, 538, 3), PEN, 3.6),
    );
    body.push(
      p.lines(
        [
          'is what the first version got. On the easy test, where true sentences are copied',
          'word for word, that same version had scored 100%.',
        ],
        160,
        541,
        18,
        't',
        INK,
        26,
      ),
    );
  }
  p.save(body);
}

for (const phone of [false, true]) {
  hero(phone);
  test(phone);
}
