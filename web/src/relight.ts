import { CLUSTER_DEFAULT_DIMS, FORWARD_GRID_BYTES, FORWARD_LIGHTS } from "../../tools/ingest/gpu_clustered_lighting.mjs";
import { copy, figure, section, seg } from "./parts";

// These are explanatory drawings, distinct from the captured scenes in the gallery.
const repeat = (count: number, draw: (i: number) => string) => Array.from({ length: count }, (_, i) => draw(i)).join("");
const number = (n: number) => n.toLocaleString("en-US");
const cells = CLUSTER_DEFAULT_DIMS.x * CLUSTER_DEFAULT_DIMS.y * CLUSTER_DEFAULT_DIMS.z;
// The previous fixed grid allocation at b9e1ae38, including bounds, headers and spill buffers.
const previousBytes = 612_472;

// Follow the static-caster sequence in gpu_csm_pcss.test.mjs. The fixed block under C
// makes it clear which shadow stays in place. The controls select a frame, not a new edit.
const shadowFrames = [
  { label: "Start", dirty: "ABC", caption: "First frame. All three spotlights need a shadow map." },
  { label: "Hold", dirty: "", caption: "Nothing moves. All three maps can be reused." },
  { label: "Replace", dirty: "AB", caption: "A loses a shadow. B gains one. C keeps its map." },
  { label: "Remove", dirty: "B", caption: "The sphere comes out. Only B needs to clear a shadow." },
];
const replacement = 2;
const sphere = `<ellipse cy="196" rx="27" ry="5" fill="#2c1424"/><circle cy="166" r="30" fill="url(#ceramic)"/>`;
const outline = `<circle cy="166" r="30" fill="none" stroke="#ffd89d" stroke-dasharray="4 4"/>`;
const shadows = `
  <defs>
    <linearGradient id="shaft" x2="0" y2="1"><stop stop-color="#fff4d0" stop-opacity=".85"/><stop offset=".25" stop-color="#ffd08a" stop-opacity=".3"/><stop offset="1" stop-color="#ffa445" stop-opacity=".06"/></linearGradient>
    <radialGradient id="pool"><stop stop-color="#ffdc99"/><stop offset=".8" stop-color="#fb9b47" stop-opacity=".75"/><stop offset="1" stop-color="#ff8535" stop-opacity="0"/></radialGradient>
    <radialGradient id="ceramic" cx=".35" cy=".1" r=".85"><stop stop-color="#fff6df"/><stop offset=".45" stop-color="#d0936a"/><stop offset=".85" stop-color="#392139"/><stop offset="1" stop-color="#191729"/></radialGradient>
  </defs>
  <path d="M0 171H480M0 196H480M0 232H480${repeat(11, i => `M${40 * i + 40} 171l${(i - 5) * 16} 80`)}" stroke="#ffffff14"/>
  ${repeat(3, i => `<g transform="translate(${88 + i * 152} 0)">
    <path d="M-70 196L-8 42H8L70 196Q0 233-70 196" fill="url(#shaft)"/>
    <path d="M0 0V24" stroke="#818391"/><rect x="-12" y="24" width="24" height="18" rx="4" fill="#272936" stroke="#555763"/>
    <ellipse cy="42" rx="10" ry="3" fill="#fff4d3"/><ellipse cy="196" rx="76" ry="21" fill="url(#pool)"/>
  </g>`)}
  <g transform="translate(392 0)">
    <ellipse cy="196" rx="33" ry="5" fill="#392139"/>
    <path d="M-22 148h44v47h-44z" fill="#986546"/><path d="M-22 148l14-7h42l-12 7" fill="#fff2bd"/><path d="M22 148l12-7v47l-12 7" fill="#422940"/>
  </g>
  ${shadowFrames.map(({ dirty }, frame) => `<g data-frame="${frame}"${frame === replacement ? "" : ' display="none"'}>
    ${frame === replacement ? `<g transform="translate(88 0)">${outline}</g><path d="M126 157Q164 127 202 157l-4-11m4 11-12-1" stroke="#fff" stroke-width="1.6" fill="none"/>` : ""}
    <g transform="translate(${frame < replacement ? 88 : 240} 0)">${frame > replacement ? outline : sphere}</g>
    ${["A", "B", "C"].map((lamp, i) => `<text x="${88 + 152 * i}" y="256" fill="${dirty.includes(lamp) ? "var(--lamp)" : "var(--y)"}">${lamp} · ${dirty.includes(lamp) ? "REDRAW" : "REUSE"}</text>`).join("")}
  </g>`).join("")}`;

const shadowControls = seg("frame", "Shadow sequence", shadowFrames.map(({ label }, i) => [String(i), label]), String(replacement)) +
  shadowFrames.map(({ caption }, i) => `<p data-caption="${i}"${i === replacement ? "" : " hidden"}>${caption}</p>`).join("");

const lights = `
  <text x="240" y="41">ONE CELL · TWO 32-BIT MASKS</text>
  ${repeat(2, row => `<g transform="translate(43 ${61 + 38 * row})">
    ${repeat(32, i => `<rect x="${i * 12.4}" width="9" height="26" rx="2" fill="${(i * 7 + 3 * row) % 13 < 5 ? "var(--lamp)" : "#252b38"}"/>`)}
  </g>`)}
  ${[previousBytes, FORWARD_GRID_BYTES].map((bytes, i) => `<g transform="translate(43 ${172 + 61 * i})">
    <text text-anchor="start">${i ? "MASK GRID" : "LIST GRID"}</text><text x="394" text-anchor="end">${number(bytes)} B</text>
    <rect y="13" width="394" height="10" rx="5" fill="#252b38"/><rect y="13" width="${394 * bytes / previousBytes}" height="10" rx="5" fill="${i ? "var(--y)" : "#8491aa"}"/>
  </g>`).join("")}`;

const daylight = `
  <defs>
    <linearGradient id="twilight" x2="0" y2="1"><stop stop-color="#263464"/><stop offset=".44" stop-color="#e5827a"/><stop offset=".61" stop-color="#ffd089"/><stop offset=".63" stop-color="#623b52"/><stop offset="1" stop-color="#131728"/></linearGradient>
    <radialGradient id="sunset"><stop stop-color="#ffed92"/><stop offset="1" stop-color="#ff9133" stop-opacity="0"/></radialGradient>
    <g id="roofline">${repeat(14, i => {
      const x = i * 36, h = Math.round(32 + 0.35 * Math.abs(x - 240) + 17 * Math.sin(i * 7));
      return `<path d="M${x} 179v-${h}l18-12 18 12v${h}z" fill="#16182c"/><path d="M${x + 9} ${185 - h}v${h - 12}m14 0v-${h - 12}" stroke="#fbbc76" stroke-width="5" stroke-dasharray="8 7" opacity="${i % 3 === 1 ? 0.15 : 0.7}"/>`;
    })}</g>
  </defs>
  <rect width="480" height="288" fill="url(#twilight)"/><circle cx="266" cy="74" r="111" fill="url(#sunset)"/><circle cx="266" cy="74" r="26" fill="#fff7c2"/>
  <path d="M105 88q34-13 58-9 22-26 49-6 21-15 39 1l58 12z" fill="#966180" opacity=".8"/>
  <use href="#roofline"/><use href="#roofline" transform="translate(0 305) scale(1 -.7)" opacity=".56"/>
  <path d="M266 166L292 288H230Z" fill="#ffcc72" opacity=".1"/>
  ${repeat(16, i => `<path d="M${235 + i * 37 % 47} ${179 + 6 * i}h${i * 17 % 42}" stroke="#ffdb97" stroke-width="2"/>`)}
  <path d="M0 179H480M0 207H480M0 252H480" stroke="#0c0d1a" stroke-width="3"/>`;

// In each illustration vary one quantity. Keep the starting drawing
// and its caption readable even before the figure script starts.
function study(name: string, title: string, states: [string, string, string][], initial = states.length - 1) {
  return {
    art: states.map(([, , drawing], i) => `<g data-study="${name}" data-step="${i}"${i === initial ? "" : ' display="none"'}>${drawing}</g>`).join(""),
    controls: seg(name, title, states.map(([label], i) => [String(i), label]), String(initial)) +
      states.map(([, caption], i) => `<p data-legend="${name}" data-step="${i}"${i === initial ? "" : " hidden"}>${caption}</p>`).join(""),
  };
}

// For a ray along screen X, the contact basis stretches X by sec(theta).
const lens = study("angle", "Angle from the centre of the lens", [0, 35, 55, 70].map(degrees => {
  const stretch = 1 / Math.cos(degrees * Math.PI / 180);
  return [`${degrees}°`, degrees ? `At ${degrees}° from centre, the spokes spread unevenly on screen so they stay evenly spaced around the viewing ray.`
    : "At the centre of the lens, equal angles on screen give equal angles around the viewing ray.",
  repeat(2, side => `<g transform="translate(${128 + 224 * side} 132)">
    <circle r="94" fill="#101728" stroke="#475771"/>
    <circle r="61" stroke="#39475e" stroke-dasharray="2 5" fill="none"/>
    ${repeat(12, i => {
      const t = i * Math.PI / 6;
      const a = Math.atan2(Math.sin(t), Math.cos(t) * (side ? stretch : 1));
      return `<g transform="rotate(${a * 180 / Math.PI})" fill="${i % 3 === 0 ? "#ffd38a" : "#64dae9"}">
        <path d="M9 0H81" stroke="currentColor" opacity=".45"/>
        <circle cx="81" r="5"/></g>`;
    })}
    <circle r="8" fill="#fff6d9"/>
    <text y="128">${side ? "ON SCREEN" : "AROUND THE RAY"}</text>
  </g>`)];
}));

const water = study("glance", "Shape of a reflected pixel", [1, 2, 3, 5].map(ratio => {
  // The production filter turns the four taps in unit-circle space above 3:1.
  const phase = ratio > 3 ? Math.atan(1 / 3) : 0;
  const a = 88 + ratio * 12, b = a / ratio;
  return [`${ratio}∶1`, ratio > 3 ? "At a grazing angle the four samples land at four different points along the long axis. The dotted line traces one reflected pixel."
    : ratio === 1 ? "Viewed straight on, this pixel covers a circle. The four dots mark the places Studio reads the reflection."
    : "As the view tilts, the footprint narrows. Two samples follow its length and two measure its width.",
  `<g transform="translate(240 144) rotate(-22)">
    ${repeat(19, i => `<rect x="${(i - 9) * 34 - 6}" y="-245" width="12" height="490" fill="${i % 4 === 0 ? "#ffd6a5" : "#4992b1"}" opacity=".23"/>`)}
    ${repeat(12, i => `<path d="M-310 ${-168+i*31}q70 -9 151 0t151 0t151 0t151 0" stroke="#86d7fa" opacity=".18" fill="none"/>`)}
    <ellipse rx="${a}" ry="${b}" fill="#124556" fill-opacity=".58" stroke="#8ef6ff" stroke-dasharray="4 4" stroke-width="2"/>
    <path d="M${-a} 0H${a}M0 ${-b}V${b}" stroke="#82dada" opacity=".68"/>
    ${repeat(4, i => `<circle cx="${a*Math.cos(phase+i*Math.PI/2)}" cy="${b*Math.sin(phase+i*Math.PI/2)}" r="8" fill="#ffda89" stroke="#181525" stroke-width="3"/>`)}
  </g>`];
}));

const surfaces = `
  <defs>
    <linearGradient id="alloy" x1=".1" y1="0" x2=".9" y2="1"><stop stop-color="#596277"/><stop offset=".4" stop-color="#ced5e8"/><stop offset=".52" stop-color="#fff"/><stop offset=".67" stop-color="#959db4"/><stop offset="1" stop-color="#2a3146"/></linearGradient>
    <pattern id="brushed" width="71" height="19" patternUnits="userSpaceOnUse" patternTransform="rotate(-23)">
      <path d="M0 2H49M16 5H71M0 9H71M7 14H60M30 16H65" stroke="#0b0e26" opacity=".36"/>
      <path d="M10 3H67M0 10H71M3 13H55M15 18H61" stroke="white" opacity=".5"/>
    </pattern>
    <pattern id="pitted" width="31" height="29" patternUnits="userSpaceOnUse">
      <path d="M2 3l3 4m7-5-2 6m8-7 1 3m6-1 5 3M4 11l-3 1m7 3 6-3m4-2 3 5m7-5-3 2M1 19l6 1m5-2 3 3m4-1-3 7m9-11 4 5M2 28l5-4m6 1-2 3m12-6 6 4" stroke="#32354f" stroke-width="1.5" opacity=".4"/>
    </pattern>
  </defs>
  ${["pitted", "brushed"].map((texture, i) => `<g transform="translate(${129 + 222 * i} 128)">
    <circle r="88" cy="5" fill="#303547"/><circle r="88" fill="url(#alloy)" stroke="#c3cde8"/>
    <circle r="86" fill="url(#${texture})"/><circle r="20" fill="#090b10" stroke="#afb6c9" stroke-width="3"/>
    <text y="127">${i ? "BRUSHED" : "SCATTERED"}</text></g>`).join("")}`;

// Match history_support's four central bilinear weights. Moving the
// sample point changes the weight of the rejected top-right corner.
const motion = study("history", "Weight lost to a depth mismatch", [
  ["Clear", "All twelve depths agree. Studio can use the full Catmull–Rom filter."],
  ["Outer", "One outer sample hits the hand. Studio falls back to the four samples inside the dotted box."],
  ["1/16", "The red sample carries 1/16 of the blend. Studio removes its colour, rebalances the other three and halves its trust in the result."],
  ["1/8", "The red sample now carries 1/8 of the blend. At this threshold the current frame supplies all the colour."],
].map(([label, caption], i) => {
  const u = i === 3 ? 0.5 : 0.25, v = 0.75;
  const lost = i < 2 ? 0 : u * (1 - v);
  const t = Math.min(1, 8 * lost), trust = 1 - t * t * (3 - 2 * t);
  return [label!, caption!, `<g transform="translate(38 45)">
    ${repeat(16, j => {
      const x = j % 4, y = Math.floor(j / 4);
      const core = x > 0 && x < 3 && y > 0 && y < 3;
      if (!core && (x === 0 || x === 3) && (y === 0 || y === 3)) return "";
      const wrong = i > 0 && x === (i === 1 ? 3 : 2) && y === 1;
      return `<g transform="translate(${x * 42} ${y * 42})">
        <rect width="37" height="37" rx="6" fill="${wrong ? "var(--x)" : core ? "var(--pool)" : "#35475b"}" opacity="${core || wrong ? 1 : 0.65}"/>
        ${wrong ? '<path d="M12 12l13 13m0-13L12 25" stroke="white" stroke-width="3"/>' : ""}
      </g>`;
    })}
    <rect x="39" y="39" width="84" height="84" rx="9" stroke="#e2fcff" stroke-dasharray="3 4" fill="none"/>
    <circle cx="${60.5 + 42 * u}" cy="${60.5 + 42 * v}" r="6" stroke="#111728" stroke-width="3" fill="#fff3bb"/>
    <text x="82" y="206">PREVIOUS FRAME</text>
  </g>
  <g transform="translate(348 126)">
    <circle r="73" fill="#0a101d" stroke="#2e3a50" stroke-width="10"/>
    ${trust ? `<circle r="73" fill="none" stroke="var(--pool)" stroke-width="10" pathLength="100"
      stroke-dasharray="${100 * trust} 100" transform="rotate(-90)"/>` : ""}
    <text y="12" style="font-size:38px;letter-spacing:-.04em">${100 * trust}%</text>
    <text y="125">WEIGHT KEPT</text>
  </g>`];
}), 2);

const budget = `
  <defs><linearGradient id="duration"><stop stop-color="#6ea4ff"/><stop offset="1" stop-color="#46d4e6"/></linearGradient></defs>
  <text x="240" y="51">GPU TIMESTAMPS</text>
  <path d="M47 136V95H433V136M47 95l11-6m-11 6 11 6m375-6-11-6m11 6-11 6" stroke="#a5b5ce" fill="none"/>
  <rect x="47" y="125" width="386" height="54" rx="6" fill="url(#duration)"/>
  <path d="M183 125v54M321 125v54" stroke="#10131a" stroke-width="4"/>
  <g fill="#07080b"><text x="115" y="157">SCENE</text><text x="252" y="157">EFFECTS</text><text x="377" y="157">OUTPUT</text></g>
  <path d="M47 183v32H433v-32" stroke="#657590" fill="none"/>
  <text x="240" y="251">ONE COMPLETED FRAME</text>`;

const topics = [
  {
    id: "shadows", label: "Shadows", art: shadows, controls: shadowControls,
    title: "Which shadows need redrawing?",
    text: [
      "Take the sphere out of spotlight A and put a second one under B. Studio checks both positions against each light’s reach. That clears the old shadow as well as drawing the new one.",
      "C keeps its cached shadow map. If Studio can’t tell how far the object extends, it refreshes every layer. The same check works for sun shadow cascades.",
      "For an eligible `InstancedMesh` with more than 512 copies, Studio can trim whole blocks outside the camera view. A fitted sun shadow needs a separate check, in groups of 16. A roof outside the frame still counts if it shades the street.",
    ],
  },
  {
    id: "lights", label: "Lights", art: lights,
    caption: `Each lit bit marks a candidate light. Grid storage fell from ${number(previousBytes)} to ${number(FORWARD_GRID_BYTES)} bytes.`,
    title: "One bit per light.",
    text: [
      `In eligible scenes with 9 to ${FORWARD_LIGHTS} lights, Studio divides the view into ${number(cells)} cells. The old list filled up at 32 lights, forcing the shader to check every light. Two 32-bit masks now fit all ${FORWARD_LIGHTS} in source order. Studio reuses the cell boundaries across frames.`,
      "A narrow spotlight keeps its soft edge, too. At a 0.02° outer angle with a 25% penumbra, the inner and outer cosines round to the same 32-bit value. Measuring squared distance between directions keeps them distinct.",
    ],
  },
  {
    id: "daylight", label: "Daylight", art: daylight,
    caption: "A cloud crosses the sun. The street and its reflection share the sky.",
    title: "A cloud softens the light below it.",
    text: [
      "With an r186 `Sky`, an environment and no explicit lights, forward Studio can infer sunlight. Cloud cover weakens that light. In a sunlit corner, contact shading darkens the diffuse fill while the direct beam keeps its own shadow.",
      "When Studio draws its own clouds, the same cloud cover can dim highlights on a façade and sunlight inside its windows. Views on one device share a 144 KiB noise table. The first frame calculates the noise directly while the table gets ready.",
      "Walk into shade and exposure adjusts in photographic stops. Cut to a different camera and the meter takes the new reading immediately. Set your own exposure away from one and Studio leaves it alone.",
      "Inside a room, a shaft of sunlight picks up the colour of each pane it crosses. Light scattered near the far wall travels through more air before reaching the eye, so it contributes a little less.",
    ],
  },
  {
    id: "lens", label: "Lens", ...lens,
    title: "A corner through a wide lens.",
    text: [
      "Look where a chair leg meets the floor. Studio checks nearby depths in twelve directions to estimate how much light the leg blocks.",
      "A red chair can also warm the floor beside it. The same patch of red has less influence on a brightly lit floor than on one in shade.",
      "Move that corner towards the edge of a wide photograph and the lens stretches it. Studio adjusts the directions of the same twelve checks. Try the angles below the drawing to see the effect on a ring of evenly spaced directions.",
    ],
  },
  {
    id: "water", label: "Water", ...water,
    title: "A railing reflected in a pool.",
    text: [
      "Lower the camera towards the water. A single pixel can now cover a long, narrow strip of the reflected railing. The shape can tilt across both axes of the image.",
      "Studio measures that shape in the reflection map for the pool and wet deck. When the strip gets thin, it staggers the same four samples along its length to pick up more of the gaps between rails.",
    ],
  },
  {
    id: "surfaces", label: "Surfaces", art: surfaces,
    caption: "Random pits scatter light in many directions. Parallel scratches favour one.",
    title: "Brushed metal keeps its grain.",
    text: [
      "From across a room, hundreds of scratches can fit inside one pixel. Studio reads the spread of directions in a normal map and adds less roughness when the scratches line up. That keeps highlights from spreading too far across the grain.",
      "This works with ordinary images loaded through `TextureLoader`. When the normal and roughness maps line up, the GPU adjusts only the green channel as it builds smaller copies. Metalness packed into blue stays intact. [Try another texture filter on a fern](#coverage).",
      "A fully metallic prop outside the room’s lightmaps skips the diffuse lookup. If a dry mirror supplies the entire sharp reflection, Studio can also skip tracing a ray through the room behind it.",
      "Change the floor’s finish and Studio captures the view again. Even the metal above it can reflect the new floor. [Try the floor and rim controls](#highlights).",
    ],
  },
  {
    id: "motion", label: "Motion", ...motion, fullEffects: true,
    title: "The wall behind a moving hand.",
    text: [
      "As the hand moves away, the wall comes back into view. Even if the colours match, Studio can tell them apart by checking the depth of each sample it wants to reuse from the previous frame.",
      "A hand coming straight towards you can stay in the same pixel. When the device has room, Studio carries the hand’s previous depth alongside its motion, even when the sideways motion is zero.",
      "The yellow dot marks the sample point. Move it closer to the red square and more of the blend lands on the wrong surface. The dial shows how much of the usual history weight survives the depth check.",
      "A sudden camera roll, a jump in projection or a change in which objects are visible can discard the old frame. The current frame always supplies the alpha.",
    ],
  },
  {
    id: "budget", label: "Frame budget", art: budget, fullEffects: true,
    caption: "The timing starts at the first scene pass and ends at output. Pass widths are illustrative.",
    title: "When the camera comes to rest.",
    text: [
      "Studio lets the lighting probes settle before averaging still frames. An edit to the lights wakes the probes again, so a lamp switched on in a quiet room can change the bounce on the walls.",
      "Opt in with `--visual-adaptive-governor` to let completed GPU timings guide internal resolution, effects and probe updates. Without timestamps the renderer holds the selected quality.",
    ],
  },
];

export const renderingSection = section({
  id: "rendering",
  title: "What’s new in *Studio*.",
  kicker: "Follow a shadow from one pool of light to the next, see how a brushed finish catches the light, or find out when the renderer can trust the last frame.",
  body: figure({
    name: "rendering", live: true, badge: "interactive", title: "Inside the renderer, in eight diagrams",
    body: `${seg("topic", "Rendering feature", topics.map(({ id, label }) => [id, label]), "shadows")}
      <div class="spreads" aria-live="polite">${topics.map(({ id, label, art, caption, controls, title, text, fullEffects }, index) => `
        <div class="spread" data-topic="${id}">
          <div class="drawing">
            <svg viewBox="0 0 480 288" aria-hidden="true" text-anchor="middle" fill="#dce4f4">${art}</svg>
            ${controls ?? `<p>${caption}</p>`}
          </div>
          <div class="feature-copy">
            <p class="micro">0${index + 1} / ${label} · ${fullEffects ? "Full effects" : "Studio"}</p>
            <h4>${title}</h4>${text.map(line => `<p>${copy(line)}</p>`).join("")}
          </div>
        </div>`).join("")}</div>`,
    note: "By default, `f3d build` uses forward Studio on eligible scenes. Request the full effects pipeline with `--visual-preset studio` or `--visual-preset cinematic` for temporal reconstruction and idle refinement. Adaptive quality is a separate opt-in.",
  }),
});
