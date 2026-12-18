// Three.js and its addons are served from the site's /scenes/ folder and loaded at run time, untyped.
declare module "/scenes/*" {
  const module: any;
  export = module;
}
