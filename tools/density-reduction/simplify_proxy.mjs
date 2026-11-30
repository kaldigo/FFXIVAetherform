// Geometry-only fitting proxy: movable vertices; original AF assets are inputs.
import fs from 'node:fs';
import path from 'node:path';
import {MeshoptSimplifier} from 'meshoptimizer/simplifier';
const folder=process.argv[2];
const config=JSON.parse(fs.readFileSync(path.join(folder,'input.json'),'utf8'));
function read(name,Type){const b=fs.readFileSync(path.join(folder,name));return new Type(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));}
await MeshoptSimplifier.ready;
const indices=read('indices.u32',Uint32Array),positions=read('positions.f32',Float32Array),attributes=read('attributes.f32',Float32Array),locks=read('locks.u8',Uint8Array);
const start=performance.now();
const [count,error]=MeshoptSimplifier.simplifyWithUpdate(indices,positions,3,attributes,config.attributeWeights.length,config.attributeWeights,locks,config.targetTriangles*3,config.errorMm,['ErrorAbsolute','RegularizeLight']);
fs.writeFileSync(path.join(folder,'indices-reduced.u32'),new Uint8Array(indices.buffer,indices.byteOffset,count*4));
fs.writeFileSync(path.join(folder,'positions-updated.f32'),new Uint8Array(positions.buffer,positions.byteOffset,positions.byteLength));
fs.writeFileSync(path.join(folder,'backend-report.json'),JSON.stringify({meshoptimizerVersion:'1.3.0',inputTriangles:indices.length/3,outputTriangles:count/3,reportedCombinedErrorMm:error,seconds:(performance.now()-start)/1000,flags:['ErrorAbsolute','RegularizeLight'],positionsUpdated:true,attributesUpdated:true},null,2)+'\n');
