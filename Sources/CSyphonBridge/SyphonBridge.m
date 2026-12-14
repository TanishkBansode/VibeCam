// Sources/CSyphonBridge/SyphonBridge.m
#import "CSyphonBridge.h"
#import <objc/runtime.h>
#import <os/lock.h>

/// Exact ABI protocol matching official SyphonMetalServer.h (BSD-2)
@protocol VCSyphonMetalServerAPI <NSObject>
- (nullable instancetype)initWithName:(nullable NSString *)name
                               device:(id<MTLDevice>)device
                              options:(nullable NSDictionary<NSString *, id> *)options;
@property (readonly) BOOL hasClients;
- (void)publishFrameTexture:(id<MTLTexture>)textureToPublish
            onCommandBuffer:(id<MTLCommandBuffer>)commandBuffer
                imageRegion:(NSRect)region
                    flipped:(BOOL)isFlipped;
- (void)stop;
@end

@implementation VCSyphonServer {
    os_unfair_lock _lock;
    id<VCSyphonMetalServerAPI> _server;
}

+ (BOOL)ensureFrameworkLoaded:(nullable NSString *)preferredPath {
    if (NSClassFromString(@"SyphonMetalServer") != Nil) {
        return YES;
    }

    NSMutableArray<NSString *> *candidates = [NSMutableArray array];
    if (preferredPath.length > 0) {
        [candidates addObject:preferredPath];
    }
    NSString *privateFW = [[NSBundle mainBundle].privateFrameworksPath
                           stringByAppendingPathComponent:@"Syphon.framework"];
    if (privateFW.length > 0) {
        [candidates addObject:privateFW];
    }
    [candidates addObject:@"/Applications/OBS.app/Contents/Frameworks/Syphon.framework"];

    for (NSString *path in candidates) {
        if (![[NSFileManager defaultManager] fileExistsAtPath:path]) continue;
        NSBundle *bundle = [NSBundle bundleWithPath:path];
        NSError *err = nil;
        if ([bundle loadAndReturnError:&err] && NSClassFromString(@"SyphonMetalServer") != Nil) {
            NSLog(@"[SyphonBridge] Loaded Syphon.framework from %@", path);
            return YES;
        } else if (err) {
            NSLog(@"[SyphonBridge] Failed loading %@: %@", path, err.localizedDescription);
        }
    }
    return NO;
}

- (nullable instancetype)initWithName:(NSString *)name
                               device:(id<MTLDevice>)device
                        frameworkPath:(nullable NSString *)frameworkPath {
    self = [super init];
    if (!self) return nil;
    _lock = OS_UNFAIR_LOCK_INIT;

    if (![VCSyphonServer ensureFrameworkLoaded:frameworkPath]) {
        return nil;
    }

    Class serverClass = NSClassFromString(@"SyphonMetalServer");
    if (!serverClass) return nil;

    id raw = [(id<VCSyphonMetalServerAPI>)[serverClass alloc] initWithName:name
                                                                    device:device
                                                                   options:nil];
    if (!raw) return nil;
    _server = raw;
    return self;
}

- (BOOL)hasClients {
    os_unfair_lock_lock(&_lock);
    id<VCSyphonMetalServerAPI> server = _server;
    os_unfair_lock_unlock(&_lock);
    return server ? server.hasClients : NO;
}

- (void)publishTexture:(id<MTLTexture>)texture
       onCommandBuffer:(id<MTLCommandBuffer>)commandBuffer
                 width:(NSUInteger)width
                height:(NSUInteger)height
               flipped:(BOOL)flipped {
    os_unfair_lock_lock(&_lock);
    id<VCSyphonMetalServerAPI> server = _server;
    os_unfair_lock_unlock(&_lock);

    if (!server) return;
    NSRect region = NSMakeRect(0.0, 0.0, (CGFloat)width, (CGFloat)height);
    [server publishFrameTexture:texture
                onCommandBuffer:commandBuffer
                    imageRegion:region
                        flipped:flipped];
}

- (void)stop {
    os_unfair_lock_lock(&_lock);
    id<VCSyphonMetalServerAPI> server = _server;
    _server = nil;
    os_unfair_lock_unlock(&_lock);

    if (server) {
        [server stop];
    }
}

- (void)dealloc {
    [self stop];
}

@end
