import { floorSample, rimVisibility } from "./figures/highlights";
import { figure, section, seg } from "./parts";

const finish = 0.1;
const tilt = 1.5;
const floor = floorSample(finish);
const repeat = (n: number, paint: (i: number) => string) => Array.from({ length: n }, (_, i) => paint(i)).join("");

// One illustration for the three close-ups. The reflected copy shares
// the sphere's highlights. Only the copy on the floor gets the blur.
const studio = `<svg class="glint-plate" viewBox="0 0 720 500" aria-hidden="true">
  <defs>
    <linearGradient id="hl-sky" x2="0" y2="1">
      <stop stop-color="#16172d"/><stop offset=".42" stop-color="#654264"/>
      <stop offset=".75" stop-color="#e88568"/><stop offset="1" stop-color="#ffcc82"/>
    </linearGradient>
    <linearGradient id="hl-glass">
      <stop stop-color="#331e32"/><stop offset=".3" stop-color="#df6b46"/>
      <stop offset=".68" stop-color="#222640"/><stop offset="1" stop-color="#0b1326"/>
    </linearGradient>
    <linearGradient id="hl-metal" x1=".35" y1="0" x2=".54" y2="1">
      <stop stop-color="#a7d6e5"/><stop offset=".035" stop-color="#507397"/>
      <stop offset=".16" stop-color="#1b223b"/><stop offset=".39" stop-color="#403752"/>
      <stop offset=".53" stop-color="#dd7660"/><stop offset=".57" stop-color="#ffd08e"/>
      <stop offset=".576" stop-color="#261a2a"/><stop offset=".72" stop-color="#0b101e"/>
      <stop offset=".93" stop-color="#363a57"/><stop offset="1" stop-color="#080815"/>
    </linearGradient>
    <linearGradient id="hl-edge">
      <stop stop-color="#fffbd0"/><stop offset=".19" stop-color="#ff9e4d"/><stop offset=".5" stop-color="#61445a"/>
      <stop offset=".83" stop-color="#63c6ef"/><stop offset="1" stop-color="#f0ffff"/>
    </linearGradient>
    <linearGradient id="hl-floor" x2="0" y2="1">
      <stop stop-color="#090b16"/><stop offset=".42" stop-color="#392536"/><stop offset="1" stop-color="#101323"/>
    </linearGradient>
    <radialGradient id="hl-night" r=".75">
      <stop stop-color="#040713" stop-opacity="0"/><stop offset="1" stop-color="#040713" stop-opacity=".93"/>
    </radialGradient>
    <radialGradient id="hl-fire">
      <stop stop-color="#fffef0"/><stop offset=".14" stop-color="#fffac0"/>
      <stop offset=".34" stop-color="#ffb055" stop-opacity=".85"/><stop offset="1" stop-color="#ff642f" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="hl-contact">
      <stop stop-color="#02030b"/><stop offset="1" stop-color="#02030b" stop-opacity="0"/>
    </radialGradient>
    <clipPath id="hl-circle"><circle r="149"/></clipPath>
    <clipPath id="hl-base"><path d="M0 296H720V500H0z"/></clipPath>
    <filter id="hl-soft"><feGaussianBlur stdDeviation="5"/></filter>
    <filter id="floor-soften" x="-20%" y="-20%" width="140%" height="140%">
      <feGaussianBlur stdDeviation="${110 * finish ** 2}"/>
    </filter>
    <g id="hl-windows">
      <path fill="url(#hl-sky)" d="M0 0H720V296H0Z"/>
      <circle cx="161" cy="213" r="133" fill="url(#hl-fire)"/>
      <path fill="#52304a" d="M0 233l45-33 39 13 50 20 51-12 83 26 122-16 98-60 52 28 83-26 97 58v65H0Z"/>
      <path fill="#201d36" d="M0 245l96-21 34 18 45 2 28 12 83-16 174 10 69-23 91 6 52-23 48 14v72H0Z"/>
      ${repeat(42, i => `<rect x="${i * 17}" y="${257 + i * 17 % 27}" width="${2 + i % 5}" height="2" rx="1" fill="#ffca87" opacity="${0.4 + i % 4 / 6}"/>`)}
      ${repeat(10, i => `<path d="M${i * 82 - 6} 0v296" stroke="#121223" stroke-width="9"/>`)}
      <path d="M0 81H720M0 243H720" stroke="#171526" stroke-width="6"/>
      <path d="M0 0H74V296H0ZM252 0H461V296H252ZM650 0H720V296H650Z" fill="#15182a"/>
      ${[74, 247, 466, 644].map((x, i) => `<g transform="translate(${x})">
        <path d="M-24 0H24V296H-24Z" fill="url(#hl-glass)"/>
        <path d="M-5 0H23V296H-5Z" fill="#131321"/>
        <path d="M-6 0V296" stroke="${i < 2 ? "#ffb76b" : "#71ccec"}" stroke-width="4"/>
      </g>`).join("")}
      <rect width="720" height="296" fill="url(#hl-night)"/>
    </g>
    <g id="hl-orb">
      <circle r="149" fill="url(#hl-metal)"/>
      <g clip-path="url(#hl-circle)">
        <path d="M-155-66Q-54-150 96-82Q29-128-122-119Z" fill="#9ac7df" opacity=".38"/>
        <path d="M-145-61Q-58-133 72-94Q-16-147-121-98Z" fill="#070e20"/>
        <path d="M-154 1Q-35 61 159-12L157 85Q25 1-156 17Z" fill="#0b0d19"/>
        <path d="M-150-30Q-71-8 123-2L152 5Q50-1-62 12Z" fill="#ffc079" opacity=".2"/>
        <path d="M-125-117Q-182 17-80 124L-47 139Q-152 63-125-117M-54-153Q-152 13-27 158L-6 154Q-111 18-54-153" fill="#090c19" opacity=".78"/>
        <path d="M50-150Q155-5 49 142L89 131Q181 2 50-150" fill="#080d1b"/>
        <path d="M85-120Q189 11 84 123L102 114Q202 9 85-120" fill="#74dcff" opacity=".85"/>
        <path d="M103-136Q196 15 99 132" fill="none" stroke="#e7ffff" stroke-width="3"/>
        <path d="M-109 67Q-53 144 81 110Q-39 167-109 67" fill="#8c7898" opacity=".43"/>
        <path d="M-126-31Q-31 48 144 0M-122-36Q-26 39 145-4" fill="none" stroke="#171325" stroke-width="3"/>
        <g data-glint opacity="${rimVisibility(tilt)}">
          <path d="M-92-125Q-152-52-125 38L-94 60Q-136-36-71-130Z" fill="#ffac58" filter="url(#hl-soft)"/>
          <path d="M-92-116Q-143-52-119 34L-98 50Q-128-45-76-120Z" fill="#fff8c7"/>
          ${repeat(5, i => `<path d="M-147 ${i * 27 - 95}l62 23" stroke="#52281b" stroke-width="3"/>`)}
          <ellipse cx="-126" cy="-52" rx="50" ry="90" fill="url(#hl-fire)" opacity=".72"/>
        </g>
        <path d="M-16-131Q35-118 76-84L85-64Q36-104-5-106Z" fill="white" opacity=".76"/>
        <path d="M-8-126Q47-110 79-78" stroke="white" stroke-width="5" fill="none"/>
        <circle cx="58" cy="-92" r="60" fill="url(#hl-fire)"/>
        <path d="M58-132l2 38 40 2-40 2-2 38-2-38-40-2 40-2Z" fill="#ffffeb"/>
      </g>
      <circle r="148" fill="none" stroke="url(#hl-edge)" stroke-width="2"/>
    </g>
  </defs>
  <use href="#hl-windows"/>
  <path d="M0 296H720V500H0Z" fill="url(#hl-floor)"/>
  <g clip-path="url(#hl-base)">
    <use href="#hl-windows" transform="translate(0 592) scale(1 -1)" opacity=".32" filter="url(#hl-soft)"/>
    <g data-reflection opacity="${0.78 * floor.coverage}" filter="url(#floor-soften)">
      <use href="#hl-orb" transform="translate(360 510) scale(1 -1)"/>
    </g>
    <path d="M0 322H720M0 378H720M0 473H720M90 296L0 349M180 296L0 456M270 296L155 500M360 296V500M450 296L565 500M540 296L720 456M630 296L720 349" stroke="#01030b" stroke-opacity=".56"/>
    <rect y="296" width="720" height="204" fill="url(#hl-night)"/>
  </g>
  <ellipse cx="360" cy="362" rx="201" ry="31" fill="url(#hl-contact)"/>
  <use href="#hl-orb" transform="translate(360 212)"/>
  ${[
    ["floor", 449, 433, 105, -40, "FLOOR"],
    ["metal", 245, 155, -94, -86, "RIM"],
    ["hdr", 418, 120, 114, -52, "GLINT"],
  ].map(([key, x, y, dx, dy, label]) => `<g class="hl-point hl-${key}" transform="translate(${x} ${y})">
    <g fill="none" stroke="white" stroke-width="1.8"><circle r="23"/><path d="M0 0l${dx} ${dy}"/></g>
    <circle r="4.5" fill="#ff5470" stroke="white" stroke-width="2"/>
    <g transform="translate(${dx} ${dy})"><rect x="-56" y="-22" width="112" height="44" rx="22" fill="#090b15" stroke="#ffffff77"/>
      <text y="7" fill="white" text-anchor="middle">${label}</text></g></g>`).join("")}
</svg>`;

// Red channel of the two constant-grey fixtures in gpu_texture_visual_pipeline.test.mjs.
// f32 resolve on Apple Metal 3, aa9e95d5 and f500e894. Each bar uses its own
// input as full scale so it shows the fraction retained, even on an SDR screen.
const readbacks = [
  { name: "Three valid corners", input: 16_384, before: 9_992, after: 16_384 },
  { name: "Full filter", input: 65_504, before: 9_992, after: 65_504 },
];
const number = (x: number) => x.toLocaleString("en-US");

export const highlightsSection = section({
  id: "highlights",
  title: "Inside a *reflection*.",
  kicker: "Roughen the floor, tilt a scratch on the metal, then follow a bright glint into the next frame.",
  body: figure({
    name: "highlights", badge: "interactive", live: true,
    title: "One chrome sphere, three decisions",
    body: `<div class="glint-layout">
      ${seg("optic", "Inspect a reflection", [["floor", "Floor"], ["metal", "Metal"], ["hdr", "HDR"]], "floor")}
      <div class="glint-scene">${studio}</div>
      <div class="glint-details">
        <div class="feature-copy" data-optic="floor">
          <p class="micro">01 / Floor · Forward Studio</p>
          <h4>How much blur does the floor need?</h4>
          <p>Studio draws the sphere from a camera mirrored across the floor. For a polished finish, it makes just one softer copy. Roughen the floor to see which smaller copies it needs.</p>
          <div class="glint-control">
            <label for="floor-finish">Floor roughness <output class="num" for="floor-finish" data-finish>${finish.toFixed(2)}</output></label>
            <input id="floor-finish" type="range" min="0.05" max="0.39" step="0.01" value="${finish}" aria-describedby="filter-count">
          </div>
          <div class="glint-levels" aria-hidden="true">${[512, 256, 128, 64].map((size, i) =>
            `<span data-resolution="${size}" class="num${i <= floor.levels ? " lit" : ""}">${size}²</span>`).join("")}</div>
          <div class="glint-key" id="filter-count"><span>Capture + filtered copies</span><b data-levels>${floor.levels} of 3 filters</b></div>
          <p>This small floor has a uniform finish. If the surface normals vary or Studio adds grain, it runs all three filters. Skipping a filter saves work but keeps the texture memory reserved.</p>
        </div>
        <div class="feature-copy" data-optic="metal">
          <p class="micro">02 / Metal · Forward Studio</p>
          <h4>Why the rim stays bright.</h4>
          <p>At the silhouette, the smooth surface normal can already point slightly away from you. A tiny scratch used to darken the rim abruptly. Studio now measures how far the scratch tips the reflection beyond that starting angle.</p>
          <div class="glint-control">
            <label for="rim-tilt">Scratch tilt <output class="num" for="rim-tilt" data-tilt>${tilt.toFixed(1)}°</output></label>
            <input id="rim-tilt" type="range" min="0" max="6" step="0.1" value="${tilt}" aria-describedby="rim-return">
          </div>
          <div class="glint-key" id="rim-return">Reflection kept at the rim <b data-reflected>${Math.round(100 * rimVisibility(tilt))}%</b></div>
          <p>The viewing angle here is 93° from the original normal. At roughness 0.20, a few degrees of tilt take the glint from bright to dark. Rougher metal spreads the transition over a wider angle.</p>
        </div>
        <div class="feature-copy" data-optic="hdr">
          <p class="micro">03 / HDR · Full effects</p>
          <h4>How bright was that glint?</h4>
          <p>Before tone mapping, the old temporal filter compressed two very different highlights to the same value. Each bar shows how much of the input survived the blend.</p>
          <div class="glint-tests">${readbacks.map(({ name, input, before, after }) => `
            <div><div class="glint-key"><strong>${name}</strong><span>Input ${number(input)}</span></div>
              ${[before, after].map((value, i) => `<div class="glint-bar"><span>${i ? "Now" : "Before"}</span>
                <i aria-hidden="true" style="--fraction:${value / input}"></i><b class="num">${number(value)}</b></div>`).join("")}
            </div>`).join("")}</div>
          <p>In the first test, one corner belongs to a different surface. In the second, every sample passes the depth check. Studio keeps matching colours intact in both cases. When colours differ, it scales them together for the blend, then restores their brightness.</p>
        </div>
      </div>
    </div>`,
    note: "The scene is an illustration. The floor and rim controls use Studio’s reflection equations. The HDR bars show linear colour values measured in Chrome on Apple Metal 3 with the 32-bit temporal filter.",
  }),
});
